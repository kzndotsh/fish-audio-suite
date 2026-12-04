"""A tiny cleartext HTTP/2 server for tests: a HEAD that never answers, a chat reply that streams."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import h2.config
import h2.connection
import h2.events


@dataclass
class H2Server:
    """Counts connections and requests. ``HEAD`` stalls; ``POST`` sends ``body`` in pieces."""

    body: list[bytes]
    connections: int = 0
    heads: int = 0
    replies: int = 0
    _server: asyncio.Server | None = field(default=None, repr=False)

    async def start(self, path: str) -> None:
        """Listen on the Unix socket ``path``: tests may not open network sockets."""
        self._server = await asyncio.start_unix_server(self._serve, path)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        conn = h2.connection.H2Connection(h2.config.H2Configuration(client_side=False))
        conn.initiate_connection()
        writer.write(conn.data_to_send())
        methods: dict[int, str] = {}
        tasks: set[asyncio.Task[None]] = set()
        try:
            while data := await reader.read(65535):
                for event in conn.receive_data(data):
                    if isinstance(event, h2.events.RequestReceived):
                        method = dict(event.headers)[b":method"].decode()
                        methods[event.stream_id] = method
                        if method == "HEAD":
                            self.heads += 1  # and never answered
                    elif (
                        isinstance(event, h2.events.StreamEnded)
                        and methods.get(event.stream_id) == "POST"
                    ):
                        self.replies += 1
                        task = asyncio.ensure_future(self._reply(conn, writer, event.stream_id))
                        tasks.add(task)
                writer.write(conn.data_to_send())
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            for task in tasks:
                task.cancel()
            writer.close()

    async def _reply(
        self, conn: h2.connection.H2Connection, writer: asyncio.StreamWriter, stream_id: int
    ) -> None:
        conn.send_headers(stream_id, [(":status", "200"), ("content-type", "text/event-stream")])
        writer.write(conn.data_to_send())
        for piece in self.body:
            await asyncio.sleep(0.02)
            conn.send_data(stream_id, piece)
            writer.write(conn.data_to_send())
            await writer.drain()
        conn.end_stream(stream_id)
        writer.write(conn.data_to_send())
        await writer.drain()
