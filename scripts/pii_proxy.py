#!/usr/bin/env python3
"""vLLM OpenAI 호환 서버 앞단에 두는 PII 마스킹 프록시 — 실험용 프로토타입.

하는 일
- 요청 본문(JSON 문자열 값 전체)에서 금융 개인정보를 찾아 마스킹한 뒤 vLLM으로 넘긴다.
- 응답 본문에도 같은 규칙을 적용한다(스트리밍이면 SSE `data:` 줄 단위).
- 마스킹 건수를 종류별로 JSON 한 줄 로그로 남긴다(감사·모니터링용).
- 사용자 입력에서 시스템 프롬프트 탈취·지시 무시 시도를 찾으면 vLLM에 보내지 않고 400으로 막는다
  (`injection_guard.py`, 규칙 기반 1차 필터).

하지 않는 일
- 규제 준수를 보증하지 않는다. 정규식 1차 필터라 이름·주소·문맥형 개인정보는 못 잡고,
  스트리밍 응답에서 PII가 두 청크에 걸쳐 끊기면 놓칠 수 있다. docs/pii-proxy.md의 한계 참고.
- 인증·권한·감사 보관은 하지 않는다. 사내 게이트웨이에 붙일 때 그 계층이 따로 필요하다.

실행
    pip install -r requirements-proxy.txt
    python3 scripts/pii_proxy.py --port 8100 --upstream http://127.0.0.1:8000
    # 클라이언트는 vLLM(8000) 대신 프록시(8100)를 본다
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import uuid
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from injection_guard import detect_texts, user_texts
from pii_mask import mask_payload, mask_text

logger = logging.getLogger("pii_proxy")
DEFAULT_UPSTREAM = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_S = float(os.environ.get("PII_PROXY_TIMEOUT", "600"))

# 프록시가 다시 보내면 안 되는 헤더(연결 단위 헤더 + 본문 길이/압축).
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "content-encoding",
    "content-type",  # 응답에서 따로 붙인다
}


def log_masking(
    request_id: str, method: str, path: str, direction: str, counts: dict[str, int]
) -> None:
    logger.info(
        json.dumps(
            {
                "event": "pii_mask",
                "request_id": request_id,
                "method": method,
                "path": path,
                "direction": direction,
                "counts": counts,
                "total": sum(counts.values()),
            },
            ensure_ascii=False,
        )
    )


def log_injection(
    request_id: str, method: str, path: str, categories: tuple[str, ...]
) -> None:
    logger.warning(
        json.dumps(
            {
                "event": "prompt_injection",
                "request_id": request_id,
                "method": method,
                "path": path,
                "blocked": bool(categories),
                "categories": list(categories),
            },
            ensure_ascii=False,
        )
    )


def _parse_json(body: bytes) -> Any | None:
    if not body:
        return None
    try:
        return json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def _wants_stream(payload: Any) -> bool:
    return isinstance(payload, dict) and bool(payload.get("stream"))


def _forward_headers(request: Request) -> dict[str, str]:
    return {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in HOP_BY_HOP and key.lower() != "host"
    }


def _response_headers(upstream_response: httpx.Response, extra: dict[str, str]) -> dict[str, str]:
    headers = {
        key: value
        for key, value in upstream_response.headers.items()
        if key.lower() not in HOP_BY_HOP
    }
    headers.update(extra)
    return headers


def _sse_chunk(line: str) -> bytes:
    # httpx의 aiter_lines()는 개행을 떼고 주므로 줄마다 "\n"을 다시 붙인다.
    # SSE는 빈 줄(개행 두 번)로 이벤트를 구분하는데, 빈 줄도 ""로 돌아와 그대로 복원된다.
    return (line + "\n").encode("utf-8")


async def _masked_stream(
    response: httpx.Response,
    client: httpx.AsyncClient,
    *,
    request_id: str,
    method: str,
    path: str,
) -> AsyncIterator[bytes]:
    """SSE 줄 단위로 응답을 마스킹해 흘려보내고, 끝나면 건수를 로그로 남긴다."""
    counts: dict[str, int] = {}
    try:
        async for line in response.aiter_lines():
            if line.startswith("data:"):
                result = mask_text(line[len("data:") :])
                for name, value in result.counts.items():
                    counts[name] = counts.get(name, 0) + value
                line = "data:" + result.text
            yield _sse_chunk(line)
    finally:
        await response.aclose()
        await client.aclose()
        log_masking(request_id, method, path, "response", counts)


def create_app(
    upstream_base_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    block_injection: bool = True,
) -> FastAPI:
    """프록시 앱을 만든다. 테스트에서는 transport로 가짜 vLLM을 끼운다."""
    upstream = (upstream_base_url or DEFAULT_UPSTREAM).rstrip("/")
    application = FastAPI(title="pii-masking-proxy", version="0.1.0")

    @application.get("/__pii_proxy/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "upstream": upstream}

    @application.api_route(
        "/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"]
    )
    async def forward(path: str, request: Request) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        route = "/" + path
        raw_body = await request.body()

        payload = _parse_json(raw_body)
        if block_injection and payload is not None:
            verdict = detect_texts(user_texts(payload))
            if verdict.blocked:
                log_injection(request_id, request.method, route, verdict.categories)
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "type": "prompt_injection_blocked",
                            "categories": list(verdict.categories),
                            "message": "요청이 프롬프트 인젝션 규칙에 걸려 차단되었습니다.",
                            "request_id": request_id,
                        }
                    },
                )

        masked_payload = payload
        request_counts: dict[str, int] = {}
        if payload is not None:
            masked_payload, request_counts = mask_payload(payload)
        log_masking(request_id, request.method, route, "request", request_counts)

        headers = _forward_headers(request)
        body = (
            json.dumps(masked_payload, ensure_ascii=False).encode("utf-8")
            if masked_payload is not None
            else raw_body
        )
        target = route + (f"?{request.url.query}" if request.url.query else "")
        client_kwargs: dict[str, Any] = {
            "base_url": upstream,
            "timeout": REQUEST_TIMEOUT_S,
        }
        if transport is not None:
            client_kwargs["transport"] = transport

        if _wants_stream(masked_payload):
            client = httpx.AsyncClient(**client_kwargs)
            upstream_request = client.build_request(
                request.method, target, content=body, headers=headers
            )
            upstream_response = await client.send(upstream_request, stream=True)
            if upstream_response.status_code != 200:
                error_body = await upstream_response.aread()
                await upstream_response.aclose()
                await client.aclose()
                return Response(
                    content=error_body,
                    status_code=upstream_response.status_code,
                    media_type=upstream_response.headers.get("content-type", "application/json"),
                    headers={"x-request-id": request_id},
                )
            return StreamingResponse(
                _masked_stream(
                    upstream_response,
                    client,
                    request_id=request_id,
                    method=request.method,
                    path=route,
                ),
                media_type=upstream_response.headers.get("content-type", "text/event-stream"),
                headers={
                    "x-request-id": request_id,
                    "x-pii-masked-request": str(sum(request_counts.values())),
                },
            )

        async with httpx.AsyncClient(**client_kwargs) as client:
            upstream_response = await client.request(
                request.method, target, content=body, headers=headers
            )

        content_type = upstream_response.headers.get("content-type", "")
        response_counts: dict[str, int] = {}
        content = upstream_response.content
        if "application/json" in content_type:
            response_payload = _parse_json(upstream_response.content)
            if response_payload is not None:
                masked_response, response_counts = mask_payload(response_payload)
                content = json.dumps(masked_response, ensure_ascii=False).encode("utf-8")
                log_masking(request_id, request.method, route, "response", response_counts)

        extra = {
            "x-request-id": request_id,
            "x-pii-masked-request": str(sum(request_counts.values())),
            "x-pii-masked-response": str(sum(response_counts.values())),
        }
        return Response(
            content=content,
            status_code=upstream_response.status_code,
            headers=_response_headers(upstream_response, extra),
            media_type=content_type or None,
        )

    return application


app = create_app()


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="vLLM 앞단 PII 마스킹 프록시 (프로토타입)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument(
        "--upstream",
        default=DEFAULT_UPSTREAM,
        help="vLLM OpenAI 호환 서버 주소 (기본: $VLLM_BASE_URL 또는 http://127.0.0.1:8000)",
    )
    parser.add_argument("--log-level", default="info")
    parser.add_argument(
        "--allow-injection",
        action="store_true",
        help="프롬프트 인젝션 차단을 끈다(로그만 남기지 않고 그대로 통과). 기본은 차단",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), format="%(message)s")
    uvicorn.run(
        create_app(args.upstream, block_injection=not args.allow_injection),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
