"""Single-loop admission and request tracing for a controlled localhost SSE exercise."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, defaultdict
from contextlib import suppress
import json
import re
from time import perf_counter


class PeerGone(Exception):
    pass


class Gate:
    """Mutations never yield. A promoted waiter owns its slot before waking."""

    def __init__(self, capacity, queue_limit):
        if (
            type(capacity) is not int
            or capacity < 1
            or type(queue_limit) is not int
            or queue_limit < 0
        ):
            raise ValueError("invalid admission limits")
        self.capacity = capacity
        self.limit = queue_limit
        self.live = set()
        self.queue = OrderedDict()
        self.events = []
        self.start = perf_counter()
        self.seen = defaultdict(asyncio.Event)

    def log(self, key, event):
        self.events.append(
            dict(
                id=key,
                event=event,
                at_ms=round(1000 * (perf_counter() - self.start), 3),
                active=len(self.live),
                waiting=len(self.queue),
            )
        )
        self.seen[key, event].set()

    def enter(self, key):
        if key in self.live or key in self.queue:
            raise ValueError("duplicate reservation")
        ready = asyncio.Event()
        if len(self.live) < self.capacity:
            self.live.add(key)
            self.log(key, "acquired")
            ready.set()
        elif len(self.queue) < self.limit:
            self.queue[key] = ready
            self.log(key, "queued")
        else:
            self.log(key, "rejected")
            return None
        return ready

    def leave(self, key):
        if self.queue.pop(key, None) is not None:
            self.log(key, "dequeued")
        elif key in self.live:
            self.live.remove(key)
            self.log(key, "released")
            if self.queue:
                next_id, ready = self.queue.popitem(last=False)
                self.live.add(next_id)
                self.log(next_id, "acquired")
                ready.set()

    async def wait(self, key, event):
        await asyncio.wait_for(self.seen[key, event].wait(), 3)


async def connected(event, peer, budget):
    phase = asyncio.create_task(event.wait())
    try:
        done, _ = await asyncio.wait(
            {phase, peer}, timeout=max(0, budget), return_when=asyncio.FIRST_COMPLETED
        )
        if peer in done:
            raise PeerGone
        if phase not in done:
            raise TimeoutError
    finally:
        phase.cancel()
        await asyncio.gather(phase, return_exceptions=True)


class Fixture:
    def __init__(self, capacity, queue_limit, first_token_budget_ms):
        self.gate = Gate(capacity, queue_limit)
        self.budget = first_token_budget_ms / 1000
        self.first = {}
        self.finish = {}
        self.truncate = set()
        self.errors = []
        self.requests = set()

    def plan(self, key, *, block_first=False, block_finish=False, truncate=False):
        if key in self.first or not re.fullmatch("[a-z0-9-]{1,50}", key):
            raise ValueError("unexpected or duplicate plan")
        self.first[key] = asyncio.Event()
        self.finish[key] = asyncio.Event()
        if not block_first:
            self.first[key].set()
        if not block_finish:
            self.finish[key].set()
        if truncate:
            self.truncate.add(key)

    async def handle(self, reader, writer):
        key = None
        peer = None
        owns = False

        def headers(status):
            label = {200: "OK", 429: "Too Many Requests", 504: "Gateway Timeout"}[
                status
            ]
            ctype = "text/event-stream" if status == 200 else "application/json"
            return (
                f"HTTP/1.1 {status} {label}\r\nConnection: close\r\n"
                f"X-Request-ID: {key}\r\nContent-Type: {ctype}\r\n\r\n"
            ).encode()

        try:
            header = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 2)).decode(
                "ascii"
            )
            lines = header.split("\r\n")
            if lines[0] != "POST /v1/completions HTTP/1.1":
                raise ValueError("Unexpected route")
            fields = {
                k.lower(): v.strip()
                for k, v in (line.split(":", 1) for line in lines[1:] if line)
            }
            key = fields["x-request-id"]
            if key not in self.first or key in self.requests:
                raise ValueError("Unexpected or duplicate ID")
            self.requests.add(key)
            length = int(fields.get("content-length", 0))
            if not 0 <= length <= 4096:
                raise ValueError("Unexpected fixture body")
            await asyncio.wait_for(reader.readexactly(length), 2)
            peer = asyncio.create_task(reader.read(1))
            gate = self.gate
            gate.log(key, "received")
            deadline = perf_counter() + self.budget
            ready = gate.enter(key)
            if ready is None:
                writer.write(headers(429) + b"{}")
                await writer.drain()
                return
            owns = True
            try:
                await connected(ready, peer, deadline - perf_counter())
                await connected(self.first[key], peer, deadline - perf_counter())
            except TimeoutError:
                gate.log(key, "timeout")
                writer.write(headers(504) + b"{}")
                await writer.drain()
                return
            payload = {"id": key, "choices": [{"text": "fixture"}]}
            writer.write(
                headers(200) + b"data: " + json.dumps(payload).encode() + b"\n\n"
            )
            await writer.drain()
            gate.log(key, "first")
            await connected(self.finish[key], peer, 3)
            if key in self.truncate:
                gate.log(key, "truncated")
                return
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
            gate.log(key, "complete")
        except (PeerGone, ConnectionResetError, BrokenPipeError):
            if key in self.first and owns:
                self.gate.log(key, "cancelled")
            else:
                self.errors.append("unexpected disconnect")
        except Exception as exc:
            self.errors.append(type(exc).__name__)
        finally:
            if owns:
                self.gate.leave(key)
            if peer:
                peer.cancel()
                await asyncio.gather(peer, return_exceptions=True)
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()
            if owns or key in self.first:
                self.gate.log(key, "closed")
