from asyncio import sleep, wait_for
from collections.abc import AsyncIterator, Callable
from typing import Protocol

from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


class JpegSource(Protocol):
    def frame_after(self, generation: int, sequence: int) -> tuple[bool, int, bytes | None]: ...


async def mjpeg(source: JpegSource, generation: int) -> AsyncIterator[bytes]:
    sequence = 0
    while True:
        active, sequence, frame = source.frame_after(generation, sequence)
        if not active:
            return
        if frame is None:
            await sleep(0.02)
            continue
        yield (
            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
            + str(len(frame)).encode("ascii")
            + b"\r\n\r\n" + frame + b"\r\n"
        )


def mjpeg_response(source: JpegSource, generation: int) -> StreamingResponse:
    return StreamingResponse(
        mjpeg(source, generation),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


async def send_updates(websocket: WebSocket, snapshot: Callable[[], BaseModel]) -> None:
    await websocket.accept()
    previous = None
    try:
        while True:
            current = snapshot()
            if current != previous:
                await websocket.send_json(current.model_dump(mode="json"))
                previous = current
            try:
                message = await wait_for(websocket.receive(), timeout=0.2)
            except TimeoutError:
                continue
            if message["type"] == "websocket.disconnect":
                return
    except (WebSocketDisconnect, OSError):
        return
