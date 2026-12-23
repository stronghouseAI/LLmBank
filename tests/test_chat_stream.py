"""A chat reply that ends, for any reason, hangs up on the engine."""

import asyncio

import pytest

from stronghouse.api.routes import _ClosingStream


def test_a_hang_up_closes_the_engine_stream():
    closed = []

    def upstream():
        try:
            while True:
                yield b"data: x\n\n"
        finally:
            closed.append(True)

    stream = upstream()
    next(stream)

    async def send(message):
        if message["type"] == "http.response.body":
            raise OSError("the listener went away")

    async def receive():
        await asyncio.sleep(10)

    response = _ClosingStream(stream, stream, media_type="text/event-stream")
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    with pytest.raises(Exception):  # noqa: B017 - Starlette's ClientDisconnect
        asyncio.run(response(scope, receive, send))
    assert closed == [True]
