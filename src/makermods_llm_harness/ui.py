"""Loopback browser controls for a single harness session."""

from __future__ import annotations

import dataclasses
import json
import math
import secrets
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .actions import Gripper, Home, MoveTool, Nudge, Rest, ToolPose, action_to_dict
from .session import Client, SessionError
from .targets import plan

DISTANCES = (2, 5, 10, 25, 50)
ANGLES = (1, 5, 10, 15, 30)
MAX_AGE_S = 1.0
ASSETS = {"/": ("index.html", "text/html"), "/panel.css": ("panel.css", "text/css"),
          "/panel.js": ("panel.js", "text/javascript"), "/guides.js": ("guides.js", "text/javascript")}


@dataclasses.dataclass(frozen=True)
class _Ticket:
    token: str
    generation: int
    step: int
    expires: float

    def matches(self, token, generation, step):
        return (token == self.token and generation == self.generation and step == self.step
                and time.monotonic() < self.expires)


@dataclasses.dataclass(frozen=True)
class _CheckedTarget(_Ticket):
    joints: dict
    action: MoveTool | Nudge


@dataclasses.dataclass(frozen=True)
class _Continuation(_Ticket):
    xyz: list
    remaining: int


def action_for(command: str, step: int, pose: ToolPose, *, custom=False):
    if command in ("open", "close"):
        return Gripper(1.0 if command == "open" else 0.0)
    if command == "home":
        return Home()
    if command == "rest":
        return Rest()
    if (command in ("down", "pitch-") and pose.pitch_deg <= -90) or (command == "pitch+" and pose.pitch_deg >= 90):
        raise ValueError("Already at the pitch limit.")
    if command == "down":
        return MoveTool(pose.xyz, pitch_deg=-90, yaw_deg=pose.yaw_deg, roll_deg=pose.roll_deg)
    axis, sign = command[:-1], command[-1:]
    if sign not in ("+", "-") or type(step) is not int:
        raise ValueError("Choose a direction and a step size.")
    delta = step if sign == "+" else -step
    if axis in ("x", "y", "z") and (step in DISTANCES or custom and 1 <= step <= 150):
        offset = tuple(delta / 1000 if a == axis else 0.0 for a in "xyz")
        return Nudge(offset, until="contact" if command == "z-" else None)
    if axis in ("pitch", "yaw", "roll") and (step in ANGLES or custom and 1 <= step <= 180):
        goal = dataclasses.asdict(pose)
        goal[axis + "_deg"] += delta
        goal["pitch_deg"] = max(-90, min(90, goal["pitch_deg"]))
        return MoveTool(**goal)
    raise ValueError("Unknown direction or step size.")


class Panel:
    def __init__(self, client: Client, top="top", wrist=None, simulation=False):
        self.client = client
        self.simulation = simulation
        status = client.request("status", panel=True)
        if len(status["arms"]) != 1:
            raise SessionError("The panel needs a session with exactly one arm.")
        self.arm, = status["arms"]
        self.robot = status["robot"]
        self.read_only = status["read_only"]
        cameras = status["cameras"]
        wrist = wrist or (f"{self.arm}_wrist" if f"{self.arm}_wrist" in cameras else "wrist")
        if top == wrist or top not in cameras or wrist not in cameras:
            raise SessionError(f"Choose distinct --top and --wrist cameras from {cameras}.")
        self.cameras = [top, wrist]
        sources = status.get("sources", {})
        self.sources = [sources.get(n) for n in self.cameras]
        if self.sources[0] and self.sources[0] == self.sources[1]:
            raise SessionError("Both cameras use the same device. Check the robot profile.")
        self.limits = status.get("limits", {})
        self.base_yaw = status.get("base_yaw", {}).get(self.arm)
        self.queue_floor = max(0.1, self.limits.get("slow_zone_m", 0.1) + 0.02)
        self._checked = None
        self._batch = None
        self._capture = threading.Lock()
        self._lock = threading.Lock()
        self._active = None
        self._stopping = False
        self._generation = 0
        self._changed = 0.0
        self._views = {}
        self._step = None

    def preview(self, telemetry=None):
        with self._capture:
            with self._lock:
                generation = self._generation
                changed = self._changed
            start = time.monotonic()
            if telemetry is None:
                reply = self.client.request("preview", timeout_s=3)
                state_start, state = start, reply
            else:
                state_start, state = telemetry
                reply = self.client.request("preview", part="frames", timeout_s=3)
            data = reply["observation"]
            pose = state["observation"]
            arm = pose["arms"].get(self.arm)
            stale = time.monotonic() - state_start > 0.5 or not arm
            reason = "Read-only session" if self.read_only else ""
            if not arm:
                reason = pose["result"]["message"] or "Arm state unavailable"
            elif arm["fault"]:
                reason = arm["fault"]
            elif (state_start < changed or stale
                  or state["generation"] != reply["generation"] or pose["step"] != data["step"]):
                reason = "Waiting for updated arm state"
            feeds = []
            age = start - state_start
            for name in self.cameras:
                frame = data["cameras"].get(name, {})
                age = max(age, frame.get("age_s", 0.0))
                if frame.get("stale") or frame.get("age_s", 0.0) >= MAX_AGE_S:
                    frame["error"] = "Stale frame"
                if frame.get("error") or not frame.get("jpeg_base64"):
                    stale = True
                elif start - frame.get("age_s", 0.0) < changed:
                    frame["error"] = "Waiting for a frame after motion"
                if frame.get("error") or not frame.get("jpeg_base64"):
                    reason = reason or f"Waiting for {name}"
                    frame.pop("jpeg_base64", None)
                feeds.append(dict(frame, name=name))
            revision = secrets.token_urlsafe(12)
            with self._lock:
                busy = (self._active is not None or self._stopping or generation != self._generation
                        or reply["moving"] or state["moving"])
                if busy or reason or data["step"] != self._step:
                    self._views.clear()
                if not busy:
                    self._views = {key: view for key, view in self._views.items() if view[0] > start}
                    if not reason:
                        self._views[revision] = (start + MAX_AGE_S - age, reply["generation"])
                    self._step = data["step"]
            return dict(robot=self.robot, name=self.arm, simulation=self.simulation, arm=arm, feeds=feeds,
                        sources=self.sources, base_yaw=self.base_yaw, limits=self.limits, queue_floor=self.queue_floor,
                        generation=reply["generation"], revision=revision, step=data["step"], busy=busy,
                        reason=reason, age_s=age, stale=stale)

    def stop(self):
        with self._lock:
            if self._stopping:
                raise SessionError("Stop already in progress.")
            self._stopping = True
            self._batch = None
            self._invalidate()
            if self._active:
                self._active.set()
        try:
            self.client.request("stop", timeout_s=5)
        finally:
            with self._lock:
                self._stopping = False
                self._invalidate()

    def _invalidate(self):
        self._checked = None
        self._generation += 1
        self._changed = time.monotonic()
        self._views.clear()

    def _view(self, request):
        if self._active or self._stopping:
            raise SessionError("Wait for the current action to finish.")
        expires, generation = self._views.get(str(request.get("revision")), (0, None))
        if self.read_only or request.get("step") != self._step or time.monotonic() >= expires:
            raise SessionError("Wait for a fresh view of the arm and both cameras.")
        return expires, generation

    @staticmethod
    def _action(request, pose, custom=False):
        command = request.get("command")
        if not isinstance(command, str):
            raise ValueError("Missing command.")
        action = action_for(command, request.get("size"), pose, custom=custom)
        speed = request.get("speed")
        if speed is not None:
            if type(speed) is not int or speed not in (5, 10):
                raise ValueError("Choose automatic, 5 or 10 degrees per second.")
            if isinstance(action, (Nudge, MoveTool)):
                action = dataclasses.replace(action, speed_deg_s=speed)
        return action

    def check(self, request):
        with self._lock:
            _, generation = self._view(request)
            epoch = self._generation
        state = self.client.state()
        arm = state.arms.get(self.arm)
        if not arm or arm.fault or not arm.enabled or state.step != request["step"]:
            raise SessionError("Check the live arm state before planning.")
        action = self._action(request, arm.tool, custom=True)
        if not isinstance(action, (Nudge, MoveTool)):
            raise ValueError("Only movement and rotation targets can be previewed.")
        preview = plan(self.client, action, arm.tool, command=request["command"], size=request.get("size"),
                       distances=(*DISTANCES, 75, 100), angles=(*ANGLES, 20, 25, 45, 60, 90))
        chosen = preview if preview["ok"] else preview["suggestion"]
        if chosen:
            if chosen is not preview:
                action = self._action(dict(request, command=chosen["command"], size=chosen["size"]),
                                      arm.tool, custom=True)
            with self._lock:
                if epoch != self._generation or state.step != self._step or self._active or self._stopping:
                    raise SessionError("Arm state changed during the check.")
                chosen["ticket"] = secrets.token_urlsafe(12)
                self._checked = _CheckedTarget(chosen["ticket"], generation, state.step, time.monotonic() + 30,
                                               arm.joints_deg, action)
        return preview

    def _checked_action(self, ticket, generation, state, arm):
        checked = self._checked
        if checked and checked.matches(ticket, generation, state.step):
            if all(abs(arm.joints_deg[j] - v) <= 0.5 for j, v in checked.joints.items()):
                return checked.action
        raise SessionError("Pose changed or target expired. Check the target again.")

    def _queue_check(self, action, arm, request, generation, previous):
        if not isinstance(action, Nudge) or action.until or request.get("ticket"):
            raise SessionError("Use single steps for descents, targets and rotations.")
        if request["batch"] is True:
            left = 2
        elif previous and previous.matches(request["batch"], generation, request["step"]):
            if math.dist(arm.tool.xyz, previous.xyz) > 0.005:
                raise SessionError("Pose changed. Check the arm.")
            left = previous.remaining - 1
        else:
            raise SessionError("Queue cancelled. Check the arm.")
        if arm.clearance_m is None or arm.clearance_m <= self.queue_floor:
            raise SessionError("Use single steps near the table.")
        if self.base_yaw is None:
            raise SessionError("This session does not support queued travel.")
        return left

    def move(self, request, cancel=None):
        with self._lock:
            expires, generation = self._view(request)
            self._active = cancel = cancel or threading.Event()
            previous, self._batch = self._batch, None
        try:
            if self.client.status()["busy"]:
                raise SessionError("The session is busy.")
            state = self.client.state()
            arm = state.arms.get(self.arm)
            if not arm or arm.fault or state.step != self._step or time.monotonic() >= expires:
                raise SessionError("Arm state changed. Check the latest view.")
            if arm.enabled is not True and (request.get("command") != "home" or "ticket" in request):
                raise SessionError("Check the workspace and use Home before jogging or gripping.")
            action = (self._checked_action(request["ticket"], generation, state, arm)
                      if "ticket" in request else self._action(request, arm.tool))
            left = self._queue_check(action, arm, request, generation, previous) if "batch" in request else 0
            if time.monotonic() >= expires:
                raise SessionError("View expired during preflight. Check the arm.")
            if cancel.is_set():
                raise SessionError("Stopped before moving.")
            reply = self.client.request("step", action=action_to_dict(action), images=False, cancel=cancel,
                                        generation=generation, expected_step=state.step,
                                        min_clearance_m=self.queue_floor if "batch" in request else None)
            obs = reply["observation"]
            result = obs["result"]
            motion = result.get("motion") or {}
            if (left and result["status"] == "done" and not result.get("contact")
                    and motion.get("progress") == 1 and not (result.get("error") or {}).get("ended_short")
                    and motion.get("position_m", math.inf) <= min(0.005, request["size"] / 2000)
                    and motion.get("angle_deg", math.inf) <= 2 and motion.get("target")):
                with self._lock:
                    if not cancel.is_set():
                        result["next"] = secrets.token_urlsafe(12)
                        self._batch = _Continuation(result["next"], generation, obs["step"], time.monotonic() + 15,
                                                    motion["target"]["xyz"], left)
            result["step"] = obs["step"]
            return result
        finally:
            with self._lock:
                self._active = None
                self._invalidate()


class PanelServer(ThreadingHTTPServer):
    def __init__(self, panel, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.panel = panel
        self.token = secrets.token_urlsafe(32)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.stream = None
        self._stream_lock = threading.Lock()

    def offer(self, sdp):
        with self._stream_lock:
            if self.stream is None:
                try:
                    from .rtc import CameraStream
                except ImportError:
                    return {"available": False}
                self.stream = CameraStream(self.panel)
        return self.stream.answer(sdp)

    def server_close(self):
        super().server_close()
        if self.stream:
            self.stream.close()


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def _send(self, status, data, mime="application/json"):
        if mime == "application/json":
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src data: blob:; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'")
        self.send_header("Referrer-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(data)

    def _handle(self):
        server = self.server
        if f"http://{self.headers.get('Host')}" != server.origin:
            return self._send(403, {"error": "Use the printed loopback URL."})
        if self.command == "GET" and self.path in ASSETS:
            name, mime = ASSETS[self.path]
            return self._send(200, (Path(__file__).parent / "panel" / name).read_bytes(), mime)
        auth = self.headers.get("Authorization", "")
        if not secrets.compare_digest(auth.encode(), f"Bearer {server.token}".encode()):
            return self._send(403, {"error": "Open the complete link printed by llm-harness ui."})
        if self.command == "GET" and self.path == "/preview":
            return self._send(200, server.panel.preview())
        if self.command == "POST" and self.headers.get("Origin") == server.origin:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 <= size <= (32768 if self.path == "/offer" else 512):
                raise ValueError("Invalid request size.")
            body = self.rfile.read(size)
            if self.path == "/offer":
                offer = json.loads(body)
                if not isinstance(offer, dict) or not isinstance(offer.get("sdp"), str):
                    raise ValueError("Expected a WebRTC offer.")
                return self._send(200, server.offer(offer["sdp"]))
            if self.path == "/stop":
                server.panel.stop()
                return self._send(200, {"status": "stopped", "message": "Stop requested. Check the arm."})
            if self.path in ("/move", "/check"):
                request = json.loads(body)
                if not isinstance(request, dict):
                    raise ValueError("Expected a command.")
                if self.path == "/check":
                    return self._send(200, server.panel.check(request))
                return self._send(200, self._move(request))
        self._send(403, {"error": "Request refused."})

    def _move(self, request):
        cancel = threading.Event()

        def watch():
            try:
                while not cancel.is_set():
                    if select.select([self.connection], [], [], 0.1)[0]:
                        if not self.connection.recv(1, socket.MSG_PEEK):
                            cancel.set()
                        return
            except (OSError, ValueError):
                cancel.set()

        threading.Thread(target=watch, daemon=True).start()
        try:
            return self.server.panel.move(request, cancel=cancel)
        finally:
            cancel.set()

    def _dispatch(self):
        try:
            try:
                self._handle()
            except (SessionError, OSError, ValueError) as exc:
                self._send(409, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass

    do_GET = do_POST = _dispatch


def serve_panel(client, args):
    if not 1 <= args.port <= 65535:
        raise SessionError("Choose a port between 1 and 65535.")
    panel = Panel(client, args.top, args.wrist, args.sim)
    with PanelServer(panel, args.port) as server:
        print(f"Open this private link in your browser: {server.origin}/#{server.token}", flush=True)
        try:
            server.serve_forever()
        finally:
            if panel._active:
                panel.stop()
