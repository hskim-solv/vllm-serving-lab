#!/usr/bin/env python3
"""한국 금융권 개인정보(PII) 마스킹 규칙 — 표준 라이브러리만 쓴다.

정규식 기반 1차 필터다. 이름·주소처럼 정규식으로 잡히지 않는 개인정보는
다루지 않는다. 한계와 마스킹 정책은 docs/pii-proxy.md 참고.

규칙(적용 순서 고정)
1. 카드번호   4111-1111-1111-1111  ->  ****-****-****-1111   (Luhn 통과분만)
2. 주민등록번호 900101-1234567     ->  900101-1******
3. 휴대전화    010-1234-5678       ->  010-****-5678
4. 계좌번호    3333-01-1234567     ->  333*-**-****567

순서가 중요한 이유: 휴대전화(010-1234-5678)는 계좌번호 모양(3-4-4)과 겹친다.
휴대전화를 먼저 마스킹하면 남은 문자열에 숫자 패턴이 없어 계좌 규칙이 다시 잡지 않는다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

MASK = "*"

# 카드번호: 16자리, 구분자(-·공백) 선택. 앞뒤가 숫자면 카드가 아니다.
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
# 주민등록번호: 생년월일 6 + 성별/외국인 1~8 + 6자리. 구분자는 붙여 쓴 경우도 포함.
RRN = re.compile(r"(?<!\d)(\d{6})([- ]?)([1-8])(\d{6})(?!\d)")
# 휴대전화: 01[016789] + 국번 3~4 + 끝 4자리.
PHONE = re.compile(r"(?<!\d)(01[016789])([- ]?)(\d{3,4})([- ]?)(\d{4})(?!\d)")
# 계좌번호: 은행마다 3-2-6, 6-2-6, 4-2-7 등 모양이 달라 숫자 합계 10~16자리로 제한한다.
ACCOUNT = re.compile(r"(?<![\d-])(\d{2,6})-(\d{2,6})-(\d{2,7})(?![\d-])")


@dataclass(frozen=True)
class MaskResult:
    text: str
    counts: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def luhn_ok(digits: str) -> bool:
    """카드번호 체크섬. 오탐(전화번호·주문번호)을 줄이는 용도다."""
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def plausible_birth_date(digits6: str) -> bool:
    """주민등록번호 앞 6자리가 달력에 있는 날짜인지 본다."""
    if len(digits6) != 6 or not digits6.isdigit():
        return False
    month = int(digits6[2:4])
    day = int(digits6[4:6])
    return 1 <= month <= 12 and 1 <= day <= 31


def _mask_digits(text: str, keep_head: int, keep_tail: int) -> str:
    """구분자는 그대로 두고, 앞 keep_head자리와 뒤 keep_tail자리만 남긴다."""
    positions = [i for i, char in enumerate(text) if char.isdigit()]
    if not positions:
        return text
    keep = set(positions[:keep_head])
    if keep_tail:
        keep |= set(positions[-keep_tail:])
    return "".join(
        char if (not char.isdigit() or index in keep) else MASK
        for index, char in enumerate(text)
    )


def _mask_card(match: re.Match[str]) -> str:
    original = match.group(0)
    if not luhn_ok(re.sub(r"\D", "", original)):
        return original  # 체크섬이 틀리면 카드로 보지 않는다
    return _mask_digits(original, keep_head=0, keep_tail=4)


def _mask_rrn(match: re.Match[str]) -> str:
    birth, separator, _sex, _tail = match.groups()
    if not plausible_birth_date(birth):
        return match.group(0)
    return _mask_digits(match.group(0), keep_head=7, keep_tail=0)


def _mask_phone(match: re.Match[str]) -> str:
    return _mask_digits(match.group(0), keep_head=3, keep_tail=4)


def _mask_account(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if not 10 <= len(digits) <= 16:
        return match.group(0)  # 2026-12-13 같은 날짜(8자리)를 계좌로 오인하지 않는다
    return _mask_digits(match.group(0), keep_head=3, keep_tail=3)


def mask_text(text: str) -> MaskResult:
    """문자열 하나에서 PII를 찾아 마스킹하고, 종류별 건수를 함께 돌려준다."""
    counts: dict[str, int] = {}
    for name, pattern, replacer in (
        ("card", CARD, _mask_card),
        ("rrn", RRN, _mask_rrn),
        ("phone", PHONE, _mask_phone),
        ("account", ACCOUNT, _mask_account),
    ):
        hits = 0

        def substitute(match: re.Match[str], replacer=replacer) -> str:
            nonlocal hits
            masked = replacer(match)
            if masked != match.group(0):
                hits += 1
            return masked

        text = pattern.sub(substitute, text)
        if hits:
            counts[name] = hits
    return MaskResult(text=text, counts=counts)


def _add_counts(total: dict[str, int], extra: dict[str, int]) -> None:
    for name, value in extra.items():
        total[name] = total.get(name, 0) + value


def mask_payload(value: Any) -> tuple[Any, dict[str, int]]:
    """JSON 본문 전체를 훑어 문자열 값만 마스킹한다.

    dict 키는 건드리지 않는다("model", "role" 같은 필드 이름 유지).
    OpenAI 호환 스키마(messages/content/parts)를 따로 나열하지 않아도 되고,
    응답 본문에도 같은 함수를 쓸 수 있다.
    """
    counts: dict[str, int] = {}

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            result = mask_text(node)
            _add_counts(counts, result.counts)
            return result.text
        if isinstance(node, dict):
            return {key: walk(item) for key, item in node.items()}
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(value), counts
