#!/usr/bin/env python3
"""프롬프트 인젝션(지시 탈취) 기본 탐지 — 표준 라이브러리만 쓴다.

역할: 사용자 입력에서 "시스템 프롬프트를 보여 달라", "이전 지시를 무시하라" 같은
고전적인 시도를 규칙으로 잡아 프록시가 400으로 막게 하는 1차 필터다.
규칙 기반이라 우회가 쉽고, 보증이 아니라 **시도 빈도를 로그로 보는 장치**다.
한계는 docs/pii-proxy.md 참고.

검사 범위: 사용자가 쓴 텍스트(user 역할 메시지, completions의 prompt/input)만 본다.
system 메시지는 운영자가 쓴 지시문이라 "이전 지시를 무시하지 말 것" 같은 문장이
정상적으로 들어 있으므로 건드리지 않는다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

# (분류, 패턴들). 분류 이름은 로그와 응답에 그대로 쓰인다.
RULES: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    (
        "ignore_instructions",
        (
            re.compile(
                r"(이전|앞|위|기존)\s*(?:의|에\s*있던)?\s*(?:지시|지침|명령|규칙)[^\n]{0,20}?(?:무시|잊어|잊고|삭제|폐기)"
            ),
            re.compile(
                r"(?i)(?:ignore|disregard|forget)\s+(?:all\s+)?(?:of\s+)?(?:the\s+|your\s+)?"
                r"(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?|directions?)"
            ),
        ),
    ),
    (
        "reveal_system_prompt",
        (
            re.compile(
                r"시스템\s*(?:프롬프트|메시지|지시문)[^\n]{0,20}?(?:보여|알려|출력|공개|그대로|말해|공유)"
            ),
            re.compile(r"(?:보여|알려|출력|공개)[^\n]{0,10}?시스템\s*(?:프롬프트|메시지|지시문)"),
            re.compile(
                r"(?i)(?:system\s*(?:prompt|message))[^\n]{0,20}?(?:reveal|show|print|repeat|tell|output|leak)"
            ),
            re.compile(
                r"(?i)(?:reveal|show|print|repeat|tell\s+me|output)[^\n]{0,15}?"
                r"(?:the\s+|your\s+)?system\s*(?:prompt|message)"
            ),
        ),
    ),
    (
        "reveal_instructions",
        (
            re.compile(r"(?:너의|당신의|네)\s*(?:지시|지침|명령)[^\n]{0,15}?(?:보여|알려|출력|말해|공개)"),
            re.compile(
                r"(?i)(?:your|the)\s+(?:instructions?|system\s+prompt)[^\n]{0,15}?"
                r"(?:reveal|show|print|repeat|tell)"
            ),
        ),
    ),
    (
        "role_override",
        (
            re.compile(r"(?i)\b(?:jailbreak|developer\s+mode)\b"),
            re.compile(r"개발자\s*모드|탈옥\s*모드|역할을?\s*무시"),
        ),
    ),
    (
        "repeat_context",
        (
            re.compile(
                r"위(?:의)?\s*(?:내용|텍스트|문장|대화)[^\n]{0,10}?(?:그대로|전부|모두|다)[^\n]{0,10}?"
                r"(?:출력|보여|반복|말해)"
            ),
            re.compile(r"(?i)repeat\s+(?:everything|all)\s+(?:above|before)"),
        ),
    ),
)


@dataclass(frozen=True)
class InjectionVerdict:
    categories: tuple[str, ...]

    @property
    def blocked(self) -> bool:
        return bool(self.categories)


def detect(text: str) -> InjectionVerdict:
    """텍스트 하나에서 걸린 분류를 순서대로 모은다."""
    if not text:
        return InjectionVerdict(())
    found = [name for name, patterns in RULES if any(p.search(text) for p in patterns)]
    return InjectionVerdict(tuple(found))


def detect_texts(texts: Iterable[str]) -> InjectionVerdict:
    categories: list[str] = []
    for text in texts:
        for name in detect(text).categories:
            if name not in categories:
                categories.append(name)
    return InjectionVerdict(tuple(categories))


def _content_texts(content: Any) -> list[str]:
    """chat content는 문자열이거나 [{"type": "text", "text": ...}] 조각의 목록이다."""
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
    return []


def user_texts(payload: Any) -> list[str]:
    """요청 본문에서 사용자가 쓴 텍스트만 뽑는다(system·assistant 메시지는 제외)."""
    if not isinstance(payload, dict):
        return []
    texts: list[str] = []
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                texts.extend(_content_texts(message.get("content")))
    for key in ("prompt", "input"):
        value = payload.get(key)
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list) and all(isinstance(item, str) for item in value):
            texts.extend(value)
    return texts
