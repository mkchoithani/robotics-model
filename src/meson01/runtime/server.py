"""Websocket policy server/client speaking the openpi-client protocol (wire-compatible reimplementation).

Protocol (openpi ``serving/websocket_policy_server.py`` / ``openpi_client.websocket_client_policy``):
  1. client connects (ws://host:port, no compression, unlimited message size);
  2. server immediately sends ``packb(metadata)`` (a dict) — the handshake;
  3. loop: client sends ``packb(obs_dict)``, server replies ``packb(policy.infer(obs) + {"server_timing": {...}})``;
  4. on an exception the server sends the traceback as a *text* frame and closes with code 1011.
  HTTP GET /healthz returns 200 "OK".
Serialization: msgpack with numpy arrays encoded as ``{b"__ndarray__": True, b"data", b"dtype", b"shape"}`` and numpy
scalars as ``{b"__npgeneric__": True, b"data", b"dtype"}`` (object/void/complex dtypes rejected — no pickle).
"""

from __future__ import annotations

import asyncio
import functools
import http
import logging
import threading
import time
import traceback
from typing import Any

import msgpack
import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------------- msgpack_numpy
def pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    try:  # convenience: torch tensors are sent as numpy arrays
        import torch  # noqa: PLC0415

        if isinstance(obj, torch.Tensor):
            return pack_array(obj.detach().cpu().numpy())
    except ImportError:  # pragma: no cover
        pass
    return obj


def unpack_array(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)
Unpacker = functools.partial(msgpack.Unpacker, object_hook=unpack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)


# ------------------------------------------------------------------------------------------------------------ server
class WebsocketPolicyServer:
    """Serves any object with ``infer(dict) -> dict`` (e.g. ``meson01.runtime.policy.Policy``)."""

    def __init__(self, policy: Any, host: str = "0.0.0.0", port: int | None = None, metadata: dict | None = None):
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata if metadata is not None else dict(getattr(policy, "metadata", {}) or {})
        self._server = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self.port: int | None = port
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        import websockets.asyncio.server as ws_server  # noqa: PLC0415

        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with ws_server.serve(
            self._handler, self._host, self._port, compression=None, max_size=None, process_request=_health_check
        ) as server:
            self._server = server
            self.port = next(iter(server.sockets)).getsockname()[1]
            self._ready.set()
            await self._stop.wait()

    # Background-thread helpers (tests, notebooks).
    def start_in_thread(self, timeout: float = 5.0) -> int:
        """Start serving in a daemon thread; returns the bound port (use port=0 for an ephemeral port)."""
        self._thread = threading.Thread(target=self.serve_forever, daemon=True, name="meson01-policy-server")
        self._thread.start()
        if not self._ready.wait(timeout):
            raise TimeoutError("policy server did not start")
        return self.port

    def stop(self, timeout: float = 5.0) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        t = getattr(self, "_thread", None)
        if t is not None:
            t.join(timeout)

    async def _handler(self, websocket) -> None:
        import websockets  # noqa: PLC0415
        import websockets.frames  # noqa: PLC0415

        logger.info("Connection from %s opened", websocket.remote_address)
        packer = Packer()
        await websocket.send(packer.pack(self._metadata))
        prev_total_time = None
        while True:
            try:
                start = time.monotonic()
                obs = unpackb(await websocket.recv())
                t0 = time.monotonic()
                action = self._policy.infer(obs)
                infer_time = time.monotonic() - t0
                action = dict(action)
                action["server_timing"] = {"infer_ms": infer_time * 1000}
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000
                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


# ------------------------------------------------------------------------------------------------------------ client
class WebsocketClientPolicy:
    """Minimal synchronous client (same behaviour as ``openpi_client.WebsocketClientPolicy``)."""

    def __init__(self, host: str = "0.0.0.0", port: int | None = None, api_key: str | None = None,
                 timeout: float | None = None, retry_s: float = 5.0):
        import websockets.sync.client as ws_client  # noqa: PLC0415

        self._uri = host if host.startswith("ws") else f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = Packer()
        headers = {"Authorization": f"Api-Key {api_key}"} if api_key else None
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                kw = dict(compression=None, max_size=None, additional_headers=headers, open_timeout=timeout)
                try:  # websockets >= 16 deprecates using connect() without a context manager unless legacy=True
                    self._ws = ws_client.connect(self._uri, legacy=True, **kw)
                except TypeError:
                    self._ws = ws_client.connect(self._uri, **kw)
                self._server_metadata = unpackb(self._ws.recv(timeout=timeout))
                break
            except ConnectionRefusedError:
                if deadline is not None and time.monotonic() > deadline:
                    raise
                logger.info("Still waiting for server at %s ...", self._uri)
                time.sleep(min(retry_s, 0.1 if deadline is not None else retry_s))
        self._timeout = timeout

    def get_server_metadata(self) -> dict:
        return self._server_metadata

    def infer(self, obs: dict) -> dict:
        self._ws.send(self._packer.pack(obs))
        response = self._ws.recv(timeout=self._timeout)
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return unpackb(response)

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self._ws.close()
