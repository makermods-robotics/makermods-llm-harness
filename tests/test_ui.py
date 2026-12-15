import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection

import pytest

from makermods_llm_harness.actions import MoveTool, Nudge, ToolPose
from makermods_llm_harness.session import SessionError
from makermods_llm_harness.ui import Panel, PanelServer, action_for

CAMERAS = ("top", "arm_wrist")
POSE = ToolPose((0.3, 0.1, 0.2), -60, 20, -10)


@pytest.mark.parametrize("sign, delta", [("+", 5), ("-", -5)])
def test_controls_move_one_axis_or_rotate_at_the_tool_point(sign, delta):
    for i, axis in enumerate("xyz"):
        offset = [0.0] * 3
        offset[i] = delta / 1000
        command = axis + sign
        assert action_for(command, 5, POSE) == Nudge(tuple(offset), until="contact" if command == "z-" else None)
    for i, axis in enumerate(("pitch", "yaw", "roll")):
        angles = [-60, 20, -10]
        angles[i] += delta
        assert action_for(axis + sign, 5, POSE) == MoveTool(POSE.xyz, *angles)
    assert action_for("down", 5, POSE) == MoveTool(POSE.xyz, -90, 20, -10)


def test_larger_steps_preserve_contact_and_pitch_limits():
    assert action_for("x+", 50, POSE) == Nudge((0.05, 0, 0))
    assert action_for("z-", 50, POSE) == Nudge((0, 0, -0.05), until="contact")
    assert action_for("roll+", 30, POSE) == MoveTool(POSE.xyz, -60, 20, 20)
    assert action_for("pitch-", 30, ToolPose(POSE.xyz, -75, 0, 0)).pitch_deg == -90


@pytest.mark.parametrize("command, size", [("x", 5), ("x+", -5), ("z-", 100), ("yaw+", True), ("move_joints", 5)])
def test_controls_reject_invalid_inputs(command, size):
    with pytest.raises(ValueError):
        action_for(command, size, POSE)


def request(view, command, size=5):
    return dict(command=command, size=size, revision=view["revision"], step=view["step"])


def test_one_arm_and_two_distinct_camera_names(served):
    _, pair = served(arms=("left", "right"), cameras=("top", "left_wrist"))
    with pytest.raises(SessionError):
        Panel(pair)
    _, single = served(arms=("left",), cameras=("top", "left_wrist"))
    with pytest.raises(SessionError):
        Panel(single, wrist="top")
    assert Panel(single).cameras == ["top", "left_wrist"]


def test_pick_and_place_with_the_simulated_panel(served):
    server, client = served(cameras=CAMERAS)
    h = server.harness
    h.models["arm"].set_home([0.28, 0, 0.185], -75)
    panel = Panel(client)

    def click(command):
        result = panel.move(request(panel.preview(), command, 25))
        assert result["status"] == "done", result["message"]
        return result

    click("home")
    click("down")
    click("open")
    for _ in range(6):
        click("z-")
    assert click("close")["grip"]["holding"]
    click("z+")
    assert h.backend.objects[0]["held_by"] == "arm"
    click("y+")
    click("open")
    cube = h.backend.objects[0]
    assert cube["held_by"] is None and cube["xyz"] == pytest.approx([0.28, 0.025, 0.02], abs=0.002)
    click("rest")
    assert not client.state().arms["arm"].enabled
    with pytest.raises(SessionError, match="Home"):
        click("z+")
    click("home")
    assert client.state().arms["arm"].enabled


@pytest.mark.parametrize("problem", ["stale", "missing", "read-only"])
def test_motion_needs_both_live_views_and_write_access(served, monkeypatch, problem):
    server, client = served(cameras=CAMERAS, read_only=problem == "read-only")
    backend = server.harness.backend
    frames = backend.images()
    if problem == "missing":
        del frames["arm_wrist"]
    if problem == "stale":
        frames["arm_wrist"].captured = time.monotonic() - 5
    monkeypatch.setattr(backend, "images", lambda: frames)
    panel = Panel(client)
    view = panel.preview()
    assert view["reason"] and view["feeds"][0]["jpeg_base64"]
    if problem != "read-only":
        assert "jpeg_base64" not in view["feeds"][1]
    with pytest.raises(SessionError):
        panel.move(request(view, "home"))
    assert client.state().step == 0


def test_stop_during_preflight_cancels_the_click_and_refuses_queued_clicks(served, monkeypatch):
    _, client = served(cameras=CAMERAS)
    panel = Panel(client)
    click = request(panel.preview(), "home")
    started, resume = threading.Event(), threading.Event()
    state = client.state

    def delayed_state():
        started.set()
        assert resume.wait(5)
        return state()

    monkeypatch.setattr(client, "state", delayed_state)
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(panel.move, click)
        try:
            assert started.wait(5) and panel.preview()["busy"]
            with pytest.raises(SessionError):
                panel.move(click)
            panel.stop()
        finally:
            resume.set()
        with pytest.raises(SessionError):
            running.result(timeout=5)
    assert not panel.preview()["busy"]
    with pytest.raises(SessionError):
        panel.move(click)
    assert state().step == 0


def test_another_tab_cannot_refresh_an_expired_view(served, monkeypatch):
    _, client = served(cameras=CAMERAS)
    panel = Panel(client)
    with monkeypatch.context() as patch:
        patch.setattr("makermods_llm_harness.ui.MAX_AGE_S", 0)
        old = panel.preview()
    current = panel.preview()
    with pytest.raises(SessionError):
        panel.move(request(old, "home"))
    assert panel.move(request(current, "home"))["status"] == "done"


def test_http_controls_require_the_private_token_and_origin_and_reject_replay(served):
    _, client = served(cameras=CAMERAS)
    with PanelServer(Panel(client), 0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()

        def send(path, body=None, **headers):
            conn = HTTPConnection(*server.server_address, timeout=5)
            try:
                conn.request("GET" if body is None else "POST", path, body, headers)
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        try:
            auth = {"Authorization": f"Bearer {server.token}"}
            assert send("/preview")[0] == 403
            assert send("/preview", Host="elsewhere.invalid", **auth)[0] == 403
            assert send("/offer", "{}", Origin=server.origin)[0] == 403
            assert send("/offer", "{}", Origin="https://elsewhere.invalid", **auth)[0] == 403
            assert send("/offer", "{}", Origin=server.origin, **auth)[0] == 409
            assert server.stream is None
            status, view = send("/preview", **auth)
            assert status == 200 and [f["name"] for f in view["feeds"]] == list(CAMERAS)
            body = json.dumps(request(view, "home"))
            assert send("/move", body, Origin="https://elsewhere.invalid", **auth)[0] == 403
            assert send("/move", body, Origin=server.origin)[0] == 403
            assert client.state().step == 0
            assert send("/move", body, Origin=server.origin, **auth)[1]["status"] == "done"
            assert send("/move", body, Origin=server.origin, **auth)[0] == 409
            assert send("/stop", "{}", Origin=server.origin, **auth)[1]["status"] == "stopped"
            assert send("/stop", "", Origin=server.origin, **auth)[0] == 200
            assert client.state().step == 1
        finally:
            server.shutdown()
            thread.join(5)


def test_stop_between_preview_and_session_admission_revokes_the_click(served):
    _, client = served(cameras=CAMERAS)
    panel = Panel(client)
    click = request(panel.preview(), "home")
    client.stop()
    with pytest.raises(SessionError, match="stopped after"):
        panel.move(click)
    assert client.state().step == 0


def test_intervening_step_invalidates_a_panel_move_at_execution(served, monkeypatch):
    _, client = served(cameras=CAMERAS)
    panel = Panel(client)
    click = request(panel.preview(), "home")
    send = client.request

    def intervene(op, **fields):
        if op == "step":
            send("step", action={"action": "observe"})
        return send(op, **fields)

    monkeypatch.setattr(client, "request", intervene)
    assert panel.move(click)["status"] == "rejected"
    assert client.state().step == 1 and not client.state().arms["arm"].enabled


def test_stop_interrupts_a_running_jog_while_both_feeds_update(served, monkeypatch):
    server, client = served(cameras=CAMERAS)
    panel = Panel(client)
    assert panel.move(request(panel.preview(), "home"))["status"] == "done"
    started = threading.Event()
    harness = server.harness
    watch = harness._watch

    def pause_after_first_tick(*args, **kwargs):
        if not started.is_set():
            started.set()
            assert harness._abort.wait(5)
        return watch(*args, **kwargs)

    monkeypatch.setattr(harness, "_watch", pause_after_first_tick)
    with ThreadPoolExecutor(1) as pool:
        move = pool.submit(panel.move, request(panel.preview(), "z-", 25))
        assert started.wait(5)
        view = panel.preview()
        assert view["busy"] and all(frame["jpeg_base64"] for frame in view["feeds"])
        assert client.request("preview")["moving"]
        panel.stop()
        try:
            assert move.result(timeout=5)["status"] == "stopped"
        except SessionError as error:
            assert "cancelled" in str(error)


def test_ui_uses_a_private_simulator_or_the_running_session(served, monkeypatch):
    from makermods_llm_harness import cli, ui

    seen = []

    def inspect(client, args):
        panel = Panel(client, args.top, args.wrist, args.sim)
        view = panel.preview()
        seen.append((view["simulation"], view["name"], panel.cameras, view["reason"]))

    monkeypatch.setattr(ui, "serve_panel", inspect)
    assert cli.main(["ui", "--sim"]) == 0
    server, client = served(arms=("left",), cameras=("overhead", "left_wrist"), read_only=True)
    assert cli.main(["ui", "--address", server.address, "--top", "overhead"]) == 0
    assert client.status()["steps"] == 0
    assert seen == [(True, "arm", list(CAMERAS), ""), (False, "left", ["overhead", "left_wrist"], "Read-only session")]


@pytest.mark.parametrize("change", ["expired", "stop", "step"])
def test_stream_needs_current_telemetry_even_with_fresh_images(served, change):
    _, client = served(cameras=CAMERAS)
    panel = Panel(client)
    start = time.monotonic()
    state = client.request("preview", part="state")
    assert not state["observation"]["cameras"]
    initial = panel.preview((start, state))
    assert not initial["reason"]
    if change == "stop":
        client.stop()
    elif change == "step":
        client.step({"action": "observe"})
    else:
        start -= 1
    view = panel.preview((start, state))
    assert view["reason"] and all(f["jpeg_base64"] for f in view["feeds"])
    for old in (initial, view):
        with pytest.raises(SessionError, match="fresh view"):
            panel.move(request(old, "home"))


def test_webrtc_previews_echo_clock_and_only_send_images_and_state(served, monkeypatch):
    import asyncio
    import struct

    rtc = pytest.importorskip("aiortc")
    monkeypatch.setattr("aioice.ice.get_host_addresses", lambda **kwargs: ["127.0.0.1"])
    _, client = served(cameras=CAMERAS)
    clock = struct.pack("!d", 1234.5)

    async def receive(server):
        peer = rtc.RTCPeerConnection(rtc.RTCConfiguration(iceServers=[]))
        channel = peer.createDataChannel("preview", ordered=False, maxRetransmits=0)
        packet = asyncio.get_running_loop().create_future()

        @channel.on("open")
        def tick():
            channel.send('{"command":"home"}')
            channel.send(clock)

        @channel.on("message")
        def got_message(data):
            if not packet.done():
                packet.set_result(data)

        try:
            offer = await peer.createOffer()
            await peer.setLocalDescription(offer)
            answer = await asyncio.to_thread(server.offer, offer.sdp)
            await peer.setRemoteDescription(rtc.RTCSessionDescription(**answer))
            return await asyncio.wait_for(packet, timeout=5)
        finally:
            await peer.close()

    with PanelServer(Panel(client), 0) as server:
        packet = asyncio.run(receive(server))
    assert packet[:8] == clock
    end = 12 + int.from_bytes(packet[8:12], "big")
    view = json.loads(packet[12:end])
    assert view["arm"] and not view["reason"] and view["step"] == 0
    assert [f["name"] for f in view["feeds"]] == list(CAMERAS)
    for frame in view["feeds"]:
        assert packet[end:end + 2] == b"\xff\xd8"
        end += frame["length"]
    assert len(packet) == end
    assert client.status()["steps"] == 0


def ready_panel(served):
    server, client = served(cameras=CAMERAS)
    server.harness.models["arm"].set_home([0.28, 0, 0.185], -75)
    panel = Panel(client)
    assert panel.move(request(panel.preview(), "home"))["status"] == "done"
    return panel


def test_direct_preview_is_nonmoving_bound_to_pose_and_single_use(served):
    panel = ready_panel(served)
    before = panel.preview()
    plan = panel.check(dict(request(before, "roll+", 60), speed=10))
    assert not plan["ok"] and plan["suggestion"]["speed_deg_s"] <= 10
    assert panel.client.status()["steps"] == before["step"]
    ticket = plan["suggestion"]["ticket"]
    click = dict(request(panel.preview(), "z-", 50), ticket=ticket)
    result = panel.move(click)
    assert result["action"]["action"] == "move_tool" and result["action"]["speed_deg_s"] == 10
    assert result["motion"]["target"] == plan["suggestion"]["target"]
    with pytest.raises(SessionError, match="expired"):
        panel.move(dict(request(panel.preview(), "roll+"), ticket=ticket))


def test_stop_revokes_checked_target_and_queued_follow_up(served):
    panel = ready_panel(served)
    result = panel.move(dict(request(panel.preview(), "x+"), batch=True))
    plan = panel.check(request(panel.preview(), "y+", 13))
    assert plan["ok"]
    panel.stop()
    with pytest.raises(SessionError, match="cancelled"):
        panel.move(dict(request(panel.preview(), "x+"), batch=result["next"]))
    with pytest.raises(SessionError, match="expired"):
        panel.move(dict(request(panel.preview(), "y+"), ticket=plan["ticket"]))


def test_clear_travel_uses_fresh_views_and_allows_two_followups(served):
    panel = ready_panel(served)
    first = panel.preview()
    token = True
    for i in range(3):
        click = dict(request(panel.preview(), "y+", 10), batch=token)
        result = panel.move(click)
        assert result["status"] == "done"
        token = result.get("next")
        assert bool(token) == (i < 2)
    final = panel.preview()
    assert final["step"] == first["step"] + 3
    assert final["arm"]["tool"]["xyz"][1] == pytest.approx(0.03, abs=0.001)
    with pytest.raises(SessionError, match="cancelled"):
        panel.move(dict(request(final, "y+"), batch=click["batch"]))


@pytest.mark.parametrize("problem", ["stopped", "rejected", "contact", "short", "missing"])
def test_no_queue_continuation_after_partial_or_uncertain_feedback(served, monkeypatch, problem):
    panel = ready_panel(served)
    original = panel.client.request

    def intercept(op, **fields):
        reply = original(op, **fields)
        if op == "step":
            result = reply["observation"]["result"]
            if problem == "short":
                result["motion"]["position_m"] = 0.011
            elif problem == "contact":
                result["contact"] = {"short_m": 0.012}
            elif problem == "missing":
                result.pop("motion")
            else:
                result["status"] = problem
        return reply

    monkeypatch.setattr(panel.client, "request", intercept)
    result = panel.move(dict(request(panel.preview(), "z+", 25), batch=True))
    assert "next" not in result


def test_clear_travel_rechecks_the_actual_path_and_never_descends(served):
    panel = ready_panel(served)
    for command in ("z-", "roll+", "close"):
        with pytest.raises(SessionError, match="single steps"):
            panel.move(dict(request(panel.preview(), command), batch=True))
    before = panel.client.state().arms["arm"]
    reply = panel.client.request("step", action={"action": "nudge", "dxyz": [0.01, 0, 0]},
                                 min_clearance_m=0.2)
    assert reply["observation"]["result"]["status"] == "rejected"
    assert panel.client.state().arms["arm"].tool == before.tool
    for _ in range(2):
        assert panel.move(request(panel.preview(), "z-", 50))["status"] == "done"
    with pytest.raises(SessionError, match="single steps"):
        panel.move(dict(request(panel.preview(), "y+"), batch=True))


def test_duplicate_camera_devices_are_refused_and_private_urls_are_redacted(served):
    server, client = served(cameras=CAMERAS)
    server.harness.backend.camera_sources = dict.fromkeys(CAMERAS, "usb:camera1")
    with pytest.raises(SessionError, match="same device"):
        Panel(client)
    server.harness.backend.camera_sources["arm_wrist"] = "url:private"
    view = Panel(client).preview()
    assert view["sources"][0] == "usb:camera1"
    assert "private" not in view["sources"][1]


def test_lost_http_connection_cancels_only_its_active_motion(served, monkeypatch):
    server, client = served(cameras=CAMERAS)
    panel = Panel(client)
    assert panel.move(request(panel.preview(), "home"))["status"] == "done"
    started, cancelled = threading.Event(), threading.Event()
    harness = server.harness
    watch = harness._watch

    def pause(*args, **kwargs):
        if not started.is_set():
            started.set()
            if harness._abort.wait(3):
                cancelled.set()
        return watch(*args, **kwargs)

    monkeypatch.setattr(harness, "_watch", pause)
    with PanelServer(panel, 0) as web:
        thread = threading.Thread(target=web.serve_forever, args=(0.01,))
        thread.start()
        conn = HTTPConnection(*web.server_address, timeout=4)
        try:
            conn.request("POST", "/move", json.dumps(request(panel.preview(), "z-", 25)),
                         {"Authorization": f"Bearer {web.token}", "Origin": web.origin})
            assert started.wait(3)
            conn.close()
            assert cancelled.wait(3)
        finally:
            conn.close()
            web.shutdown()
            thread.join(timeout=5)
