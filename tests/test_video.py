"""Video recording with simulated arms and SDK-shaped cameras. No physical devices."""

import time

import cv2
import numpy as np
import pytest

from makermods_llm_harness import cli
from makermods_llm_harness.backends import real, video
from makermods_llm_harness.backends.base import ArmInfo
from makermods_llm_harness.backends.camera_process import CameraProcess
from makermods_llm_harness.robot import Robot
from metal_arm.testing import simulated_arm

CAMERAS = """
import time
import numpy as np
from metal_arm.cameras import Frame

class Camera:
    def __init__(self, camera_id):
        self.channel = int(camera_id)

    def open(self):
        pass

    def newest(self, max_age_s=None):
        t = time.monotonic()
        image = np.zeros((96, 128, 3), np.uint8)
        image[:, :, self.channel] = 100 + int(t * 150) % 150
        return Frame(image, time.time(), t)

    def close(self):
        pass
"""


def test_three_cameras_record_between_observations(tmp_path, monkeypatch):
    (tmp_path / "video_cameras.py").write_text(CAMERAS)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.syspath_prepend(str(tmp_path))
    names = ["top", "left_wrist", "right_wrist"]
    cameras = {name: CameraProcess("video_cameras", str(i)) for i, name in enumerate(names)}
    arm, _ = simulated_arm()
    root = tmp_path / "videos"
    backend = real.RealBackend("metal", {}, {}, [ArmInfo("arm", "metal")], arms={"arm": arm},
                               cameras=cameras, video_dir=root)
    try:
        assert set(backend.images()) == set(names)
        time.sleep(0.8)
        assert set(backend.images()) == set(names)
    finally:
        backend.close()
    paths = sorted(root.glob("*/*.mp4"))
    assert len(paths) == 3
    counts = []
    for i, path in enumerate(paths):
        assert names[i] in path.name
        capture = cv2.VideoCapture(str(path))
        try:
            assert capture.get(cv2.CAP_PROP_FPS) == video.FPS
            frames = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame.mean(axis=(0, 1)))
        finally:
            capture.release()
        counts.append(len(frames))
        assert len(frames) >= 15
        assert np.argmax(frames, axis=1).tolist() == [i] * len(frames)
        assert np.ptp(np.array(frames)[:, i]) > 30
    assert max(counts) - min(counts) <= 3


def test_video_parts_and_missing_frames(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(video, "PART_FRAMES", 4)

    class Camera:
        def newest(self, max_age_s=None):
            if max_age_s is None:
                return (np.full((48, 64, 3), 255, np.uint8), time.time())
            return None

    recorder = video.Recorder(Camera(), tmp_path / "top", time.monotonic())
    try:
        deadline = time.monotonic() + 4
        while not (tmp_path / "top-0002.mp4").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        recorder.close()
    assert (tmp_path / "top-0002.mp4").exists()
    assert "missing frames" in capsys.readouterr().err
    capture = cv2.VideoCapture(str(tmp_path / "top-0001.mp4"))
    try:
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 4
        ok, image = capture.read()
        assert ok and image.max() < 10
    finally:
        capture.release()


def test_low_disk_space_stops_only_recording(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    monkeypatch.setattr(video.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    camera = SimpleNamespace(newest=lambda: (np.zeros((48, 64, 3), np.uint8), time.time()))
    recorder = video.Recorder(camera, tmp_path / "top", time.monotonic())
    recorder.worker.join(timeout=3)
    assert not recorder.worker.is_alive()
    assert "free disk space" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.mp4"))


@pytest.mark.parametrize("command", [["serve"], ["run", "task"], ["mcp"]])
@pytest.mark.parametrize("flags,enabled", [([], True), (["--no-record"], False), (["--record"], True)])
def test_real_session_recording_defaults(command, flags, enabled, tmp_path, monkeypatch):
    args = cli.build_parser().parse_args([*command, *flags])
    assert args.record is enabled
    robot = Robot.from_dict("bench", {"arms": {"arm": {"backend": "gs_usb"}}, "cameras": {"top": "index:0"}})
    log = cli.EpisodeLog(tmp_path)
    monkeypatch.setattr(cli.Harness, "open", lambda robot, **kw: kw["backend_options"])
    try:
        options = cli._open_logged(robot, log, record=args.record, backend_options={"attach": True})
        assert options.get("video_dir") == (log.run_dir / "videos" if enabled else None)
        assert options["attach"]
    finally:
        log.close()
