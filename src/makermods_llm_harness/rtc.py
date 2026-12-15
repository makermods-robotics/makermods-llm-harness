"""Optional WebRTC transport for live panel previews."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import threading
import time

from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from .session import SessionError


def _packet(view):
    images = []
    for feed in view["feeds"]:
        image = base64.b64decode(feed.pop("jpeg_base64", ""))
        feed["length"] = len(image)
        images.append(image)
    header = json.dumps(view, allow_nan=False).encode()
    return struct.pack("!I", len(header)) + header + b"".join(images)


class CameraStream:
    """Share a camera read across viewers and skip peers still sending the previous frame."""

    def __init__(self, panel):
        self.panel = panel
        self.peers = {}
        self.telemetry = None
        self.started = threading.Event()
        self.thread = threading.Thread(target=asyncio.run, args=(self._serve(),), daemon=True)
        self.thread.start()
        self.started.wait()

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.done = asyncio.Event()
        self.started.set()
        tasks = [asyncio.create_task(self._state()), asyncio.create_task(self._frames())]
        await self.done.wait()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(peer.close() for peer in list(self.peers)))

    def close(self):
        self.loop.call_soon_threadsafe(self.done.set)
        self.thread.join(timeout=5)

    def answer(self, sdp):
        future = asyncio.run_coroutine_threadsafe(self._answer(sdp), self.loop)
        try:
            return future.result(timeout=5)
        except Exception as exc:
            future.cancel()
            raise SessionError("Camera connection unavailable.") from exc

    async def _answer(self, sdp):
        if len(self.peers) >= 4:
            raise SessionError("Too many viewers.")
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        viewer = self.peers[peer] = Viewer()

        @peer.on("connectionstatechange")
        async def changed():
            if peer.connectionState in ("failed", "closed"):
                self.peers.pop(peer, None)
                await peer.close()

        @peer.on("datachannel")
        def connected(channel):
            if channel.label != "preview" or viewer.channel is not None:
                channel.close()
                return
            viewer.channel = channel
            channel.on("message", viewer.tick)

        try:
            await peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
            await peer.setLocalDescription(await peer.createAnswer())
            return {"type": "answer", "sdp": peer.localDescription.sdp}
        except BaseException:
            self.peers.pop(peer, None)
            await peer.close()
            raise

    async def _state(self):
        while True:
            start = time.monotonic()
            if any(v.ready(start) for v in self.peers.values()):
                try:
                    state = await asyncio.to_thread(self.panel.client.request, "preview", part="state", timeout_s=2)
                    self.telemetry = start, state
                except (OSError, SessionError):
                    self.telemetry = None
            else:
                self.telemetry = None
            await asyncio.sleep(max(0.01, start + 0.1 - time.monotonic()))

    async def _frames(self):
        while True:
            start = time.monotonic()
            ready = []
            for peer, viewer in list(self.peers.items()):
                if start - viewer.seen > 10:
                    self.peers.pop(peer)
                    await peer.close()
                elif viewer.ready(start) and viewer.clock != viewer.sent and not viewer.channel.bufferedAmount:
                    ready.append((viewer, viewer.clock))
            if ready and self.telemetry:
                try:
                    packet = _packet(await asyncio.to_thread(self.panel.preview, self.telemetry))
                except (OSError, SessionError, ValueError):
                    packet = None
                for viewer, clock in ready:
                    if packet and viewer.channel.readyState == "open":
                        try:
                            viewer.channel.send(clock + packet)
                            viewer.sent = clock
                        except ValueError:
                            viewer.channel.close()
            await asyncio.sleep(max(0.001, start + 1 / 30 - time.monotonic()))


class Viewer:
    def __init__(self):
        self.channel = None
        self.clock = None
        self.sent = None
        self.seen = time.monotonic()

    def tick(self, message):
        # Echo a browser timestamp sampled before capture so transit time counts against freshness.
        if isinstance(message, bytes) and len(message) == 8:
            self.clock = message
            self.seen = time.monotonic()

    def ready(self, now):
        return self.clock and now - self.seen < 1 and self.channel.readyState == "open"
