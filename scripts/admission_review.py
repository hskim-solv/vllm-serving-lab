"""Run python -m scripts.admission_review to exercise a local SSE fixture.

One active slot and one queue position. Timings only check that the injected
delay and timeout were exercised. They are not model or GPU benchmarks.
"""

import asyncio
from collections import Counter, deque
import json
from math import isfinite
from time import perf_counter

from scripts import loadgen
from scripts.admission_fixture import Fixture

CONFIG = {"capacity": 1, "queue_limit": 1, "first_token_budget_ms": 180}

# Each independent client must observe the expected status and completion flag.
EXPECTED = {
    "initial-success": (200, "complete", True),
    "delayed-first": (200, "complete", True),
    "cancel-in-flight": (200, "cancelled", False),
    "recovery-after-cancel": (200, "complete", True),
    "first-token-timeout": (504, "timeout", False),
    "recovery-after-timeout": (200, "complete", True),
    "occupy-slot": (200, "complete", True),
    "cancel-waiter": (0, "cancelled", False),
    "pending": (200, "complete", True),
    "over-limit": (429, "rejected", False),
    "recovery-after-limit": (200, "complete", True),
    "truncated": (200, "truncated", False),
    "recovery-after-eof": (200, "complete", True),
}


def require(test, message):
    if not test:
        raise ValueError(message)


async def request(port, key, *, stop_after_first=False, abort=None):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    start = perf_counter()
    response = {"id": key, "status": 0, "done": False, "first_ms": None}
    try:
        req = (
            f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"X-Request-ID: {key}\r\nContent-Length: 2\r\n\r\n" + "{}"
        )
        writer.write(req.encode())
        await writer.drain()
        if abort:
            await abort.wait()
            return response
        hdr = (await reader.readuntil(b"\r\n\r\n")).decode("ascii")
        response["status"] = int(hdr.split(" ")[1])
        require(f"X-Request-ID: {key}\r\n" in hdr, "invalid request header")
        async for line in reader:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                response["done"] = response["first_ms"] is not None
                break
            item = json.loads(data)
            require(item["id"] == key, "response ID mismatch")
            if item["choices"][0]["text"] and response["first_ms"] is None:
                response["first_ms"] = round((perf_counter() - start) * 1000, 3)
            if stop_after_first:
                break
        return response
    finally:
        writer.close()
        await writer.wait_closed()


async def check_loadgen():
    """Control the load generator with one complete and one truncated stream."""
    model = Fixture(**CONFIG)
    results = {}
    async with await asyncio.start_server(model.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        for key, partial in (("full", False), ("partial", True)):
            model.plan(key, truncate=partial)
            row = await asyncio.to_thread(
                loadgen.one_request,
                f"http://127.0.0.1:{port}",
                "mock",
                "test",
                1,
                2,
                request_id=key,
            )
            await model.gate.wait(key, "closed")
            results[key] = (row.ok, row.error, row.out_tokens)
    require(not model.errors, "fixture control error")
    require(
        results["full"] == (True, "", 1), "loadgen did not recognize a complete stream"
    )
    return dict(
        loadgen_ok=results["partial"][0],
        loadgen_error=results["partial"][1],
        partial_tokens=results["partial"][2],
        full_ok=results["full"][0],
    )


async def exercise():
    cfg = CONFIG.copy()
    model = Fixture(**cfg)
    g = model.gate
    clients = []
    async with await asyncio.start_server(model.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]

        async def complete(key, first=False, stop=False, truncate=False):
            model.plan(key, block_first=first, block_finish=stop, truncate=truncate)
            clients.append(await request(port, key, stop_after_first=stop))
            await g.wait(key, "closed")

        await complete("initial-success")
        model.plan("delayed-first", block_first=True)
        delayed = asyncio.create_task(request(port, "delayed-first"))
        await g.wait("delayed-first", "acquired")
        asyncio.get_running_loop().call_later(0.035, model.first["delayed-first"].set)
        clients.append(await delayed)
        await g.wait("delayed-first", "closed")
        await complete("cancel-in-flight", stop=True)
        await complete("recovery-after-cancel")
        await complete("first-token-timeout", first=True)
        await complete("recovery-after-timeout")
        model.plan("occupy-slot", block_finish=True)
        holder = asyncio.create_task(request(port, "occupy-slot"))
        await g.wait("occupy-slot", "first")
        model.plan("cancel-waiter")
        abort = asyncio.Event()
        waiter = asyncio.create_task(request(port, "cancel-waiter", abort=abort))
        await g.wait("cancel-waiter", "queued")
        abort.set()
        clients.append(await waiter)
        await g.wait("cancel-waiter", "closed")
        model.plan("pending")
        pending = asyncio.create_task(request(port, "pending"))
        await g.wait("pending", "queued")
        await complete("over-limit")
        model.finish["occupy-slot"].set()
        clients.extend(await asyncio.gather(holder, pending))
        await g.wait("occupy-slot", "closed")
        await g.wait("pending", "closed")
        await complete("recovery-after-limit")
        await complete("truncated", truncate=True)
        await complete("recovery-after-eof")
    require(not model.errors, "fixture failure")
    return dict(
        config=cfg,
        events=g.events,
        client=clients,
        eof_comparison=await check_loadgen(),
    )


def lifecycle(key, outcome):
    if outcome == "rejected":
        return ["received", "rejected", "closed"]
    if key == "cancel-waiter":
        return ["received", "queued", "cancelled", "dequeued", "closed"]
    prefix = ["received"]
    if key == "pending":
        prefix.append("queued")
    prefix.append("acquired")
    if outcome != "timeout":
        prefix.append("first")
    return [*prefix, outcome, "released", "closed"]


def valid_time(t):
    return type(t) in (int, float) and isfinite(t) and t >= 0


def validate(raw):
    """Replay an event stream without trusting the fixture's slot counters."""
    require(raw.get("config") == CONFIG, "configuration drift")
    clients = {x["id"]: x for x in raw["client"]}
    require(
        len(clients) == len(raw["client"]) and clients.keys() == EXPECTED.keys(),
        "missing or duplicate client",
    )
    active = set()
    queue = deque()
    remaining = {
        key: deque(lifecycle(key, outcome)) for key, (_, outcome, _) in EXPECTED.items()
    }
    elapsed = {}
    order = {}
    peak_live = peak_waiting = 0
    previous = 0
    for i, event in enumerate(raw["events"]):
        key, step, t = event["id"], event["event"], event["at_ms"]
        require(valid_time(t) and t >= previous, "inconsistent clock")
        previous = t
        require(
            key in remaining and remaining[key] and remaining[key].popleft() == step,
            "invalid lifecycle",
        )
        if step == "queued":
            require(len(active) == CONFIG["capacity"], "queued with a free slot")
            queue.append(key)
        elif step == "acquired":
            if queue:
                require(queue.popleft() == key, "queue order")
            active.add(key)
        elif step == "released":
            require(key in active, "unowned release")
            active.remove(key)
        elif step == "dequeued":
            require(key in queue, "invalid withdrawal")
            queue.remove(key)
        elif step == "rejected":
            require(
                len(queue) == CONFIG["queue_limit"]
                and len(active) == CONFIG["capacity"],
                "early rejection",
            )
        elif step == "closed":
            require(key not in active and key not in queue, "leaked reservation")
        elif step == "cancelled":
            require(key in active or key in queue, "unowned cancellation")
        elif step != "received":
            require(key in active, "event without an active slot")
        elapsed[key, step] = t
        order[key, step] = i
        peak_live = max(peak_live, len(active))
        peak_waiting = max(peak_waiting, len(queue))
        require(
            event["active"] == len(active) and event["waiting"] == len(queue),
            "gauge mismatch",
        )
        require(
            peak_live <= CONFIG["capacity"] and peak_waiting <= CONFIG["queue_limit"],
            "budget exceeded",
        )
    require(
        not any(remaining.values()) and not active and not queue, "incomplete trace"
    )

    outcomes = Counter()
    for key, (code, end, done) in EXPECTED.items():
        client = clients[key]
        require(
            client["status"] == code and client["done"] is done, f"{key} client result"
        )
        first = client["first_ms"]
        require(first is None or valid_time(first), "invalid token latency")
        require(
            ((key, "first") in elapsed) == (first is not None), "first token accounting"
        )
        outcomes[end] += 1
    require(
        elapsed["first-token-timeout", "timeout"]
        - elapsed["first-token-timeout", "received"]
        >= CONFIG["first_token_budget_ms"] - 1,
        "timeout too early",
    )
    require(
        elapsed["delayed-first", "first"] - elapsed["delayed-first", "received"] >= 30,
        "delay not exercised",
    )
    for failed, recovered in [
        ("cancel-in-flight", "recovery-after-cancel"),
        ("first-token-timeout", "recovery-after-timeout"),
        ("cancel-waiter", "pending"),
        ("over-limit", "recovery-after-limit"),
        ("truncated", "recovery-after-eof"),
    ]:
        require(
            order[failed, "closed"] < order[recovered, "received"], "recovery order"
        )
    require(
        order["pending", "queued"]
        < order["over-limit", "rejected"]
        < order["pending", "acquired"],
        "no actual saturation",
    )
    check = raw.get("eof_comparison", {})
    require(
        check.get("loadgen_ok") is False
        and check.get("full_ok") is True
        and check.get("loadgen_error") == "incomplete stream"
        and check.get("partial_tokens") == 0,
        "loadgen EOF control failed",
    )
    samples = sum(row["done"] for row in clients.values())
    return dict(
        requests=len(clients),
        outcomes=dict(outcomes),
        success_samples=samples,
        non_success=len(clients) - samples,
        peak_live=peak_live,
        peak_waiting=peak_waiting,
        residual=[len(active), len(queue)],
        eof_comparison=check,
    )


def review():
    raw = asyncio.run(asyncio.wait_for(exercise(), timeout=10))
    return validate(raw)


if __name__ == "__main__":
    print(json.dumps(review(), indent=2))
