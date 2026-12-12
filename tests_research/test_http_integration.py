"""Real async client against a disposable local Unix-socket service, never the provider.

External sockets remain blocked; the local fixture uses a temporary Unix socket.
No actual credential is used. These test cancellation at the HTTP peer rather
than inferring resource closure solely from mock context-manager callbacks.
"""

from __future__ import annotations

import asyncio
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from trade_hub.data import ingestion


@asynccontextmanager
async def local_http(monkeypatch, handler):
    """Use the real client/parser without TCP or external network access."""
    with tempfile.TemporaryDirectory(prefix="th-http-") as directory:
        path = str(Path(directory) / "http.sock")
        server = await asyncio.start_unix_server(handler, path=path)
        original = ingestion.aiohttp.ClientSession

        def session(**kwargs):
            return original(
                connector=ingestion.aiohttp.UnixConnector(path=path), **kwargs
            )

        monkeypatch.setattr(ingestion.aiohttp, "ClientSession", session)
        monkeypatch.setattr(ingestion, "BASE_URL", "http://fixture/query")
        async with server:
            yield


@pytest.mark.parametrize("status", [200, 302])
def test_native_client_loopback_response_and_redirect(monkeypatch, status):
    async def run():
        body = b'{"Symbol":"A"}'

        async def handler(reader, writer):
            try:
                request = await reader.readuntil(b"\r\n\r\n")
                assert b"apikey=test-only" in request
                writer.write(
                    f"HTTP/1.1 {status} Test\r\nContent-Length: {len(body)}\r\nLocation: https://example.org/never\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async with local_http(monkeypatch, handler):
            if status == 200:
                assert (
                    await ingestion.default_transport({"apikey": "test-only"}, 2)
                    == body
                )
            else:
                with pytest.raises(ingestion.ProviderError, match="redirect refused"):
                    await ingestion.default_transport({"apikey": "test-only"}, 2)

    asyncio.run(run())


def test_cancellation_reaches_http_peer_before_return(monkeypatch):
    async def run():
        disconnected = asyncio.Event()

        async def handler(reader, writer):
            try:
                await reader.readuntil(b"\r\n\r\n")
                # Never produce a response. A native cancelled request must close
                # the HTTP peer, rather than abandon a blocking worker thread.
                assert await reader.read() == b""
            finally:
                writer.close()
                await writer.wait_closed()
                disconnected.set()

        async with local_http(monkeypatch, handler):
            client = ingestion.Provider("test-only", timeout=0.1, attempts=1)
            with pytest.raises(ingestion.RetryableError):
                await client.fetch(ingestion.Request("OVERVIEW", "A"))
            await asyncio.wait_for(disconnected.wait(), 2)

    asyncio.run(run())
