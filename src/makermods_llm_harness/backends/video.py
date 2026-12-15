"""Continuous, silent video from the SDK's latest BGR frames, inside each camera helper."""

from __future__ import annotations

import shutil
import sys
import threading
import time
from pathlib import Path

FPS = 30
PART_FRAMES = 5 * 60 * FPS
RESERVE_BYTES = 512 * 1024 * 1024


class Recorder:
    """Sample on a common monotonic clock. Encoding never runs on the camera request or arm control thread."""

    def __init__(self, camera, prefix: Path, start: float):
        self.camera = camera
        self.prefix = prefix
        self.start = start
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, name="video", daemon=True)
        self.worker.start()

    def close(self) -> None:
        self.stop.set()
        self.worker.join()

    def _run(self) -> None:
        writer = None
        try:
            import cv2
            import numpy as np

            first = self.camera.newest()
            if first is None:
                raise OSError("no initial frame")
            h, w = first[0].shape[:2]
            black = np.zeros((h, w, 3), dtype=np.uint8)
            missing = False
            index = 0
            while not self.stop.wait(max(0, self.start + index / FPS - time.monotonic())):
                if index % FPS == 0 and shutil.disk_usage(self.prefix.parent).free < RESERVE_BYTES:
                    raise OSError("less than 512 MiB of free disk space")
                if index % PART_FRAMES == 0:
                    if writer is not None:
                        writer.release()
                    path = self.prefix.parent / f"{self.prefix.name}-{index // PART_FRAMES + 1:04d}.mp4"
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
                    if not writer.isOpened():
                        raise OSError(f"could not open {path}")
                    print(f"Recording {path}", file=sys.stderr, flush=True)

                frame = self.camera.newest(1.0)
                if frame is None and not missing:
                    print(f"{self.prefix}: missing frames, recording black", file=sys.stderr, flush=True)
                missing = frame is None
                image = black if missing else frame[0]
                if image.shape != black.shape:
                    raise ValueError(f"camera changed frame shape to {image.shape}")
                writer.write(image)
                index += 1
                if time.monotonic() - (self.start + index / FPS) > 2:
                    raise OSError("encoder fell over two seconds behind real time")
        except Exception as exc:
            print(f"Video recording stopped for {self.prefix}: {exc}", file=sys.stderr, flush=True)
        finally:
            if writer is not None:
                writer.release()
