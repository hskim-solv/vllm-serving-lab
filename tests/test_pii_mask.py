"""PII 마스킹 규칙 단위 테스트 — 정상 마스킹과 비-PII 통과만 본다."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pii_mask  # noqa: E402


def test_masks_resident_registration_number_and_keeps_birth_date():
    result = pii_mask.mask_text("주민등록번호 900101-1234567 로 조회")
    assert result.text == "주민등록번호 900101-1****** 로 조회"
    assert result.counts == {"rrn": 1}
    assert result.total == 1


def test_does_not_mask_impossible_birth_date():
    # 13월 45일은 주민등록번호 앞자리가 될 수 없다 — 다른 13자리 숫자를 건드리지 않는다.
    result = pii_mask.mask_text("접수번호 991345-1234567")
    assert result.text == "접수번호 991345-1234567"
    assert result.total == 0


def test_masks_phone_with_and_without_separators():
    result = pii_mask.mask_text("010-1234-5678 / 010 9876 5432 / 01012345678")
    assert "010-****-5678" in result.text
    assert "010 **** 5432" in result.text
    assert "010****5678" in result.text
    assert result.counts == {"phone": 3}


def test_masks_card_number_and_keeps_last_four():
    hyphen = pii_mask.mask_text("카드 4111-1111-1111-1111 승인")
    spaced = pii_mask.mask_text("카드 4111 1111 1111 1111 승인")
    assert hyphen.text == "카드 ****-****-****-1111 승인"
    assert spaced.text == "카드 **** **** **** 1111 승인"
    assert hyphen.counts == {"card": 1}


def test_card_checksum_guard_leaves_random_16_digits():
    # Luhn 검사에서 떨어지는 16자리는 카드로 보지 않는다(오탐 방지).
    result = pii_mask.mask_text("송장 1234 5678 9012 3456")
    assert result.text == "송장 1234 5678 9012 3456"
    assert result.total == 0


def test_masks_account_numbers_of_different_bank_shapes():
    result = pii_mask.mask_text("카카오뱅크 3333-01-1234567, 신한 110-123-456789")
    assert "333*-**-****567" in result.text
    assert "110-***-***789" in result.text
    assert result.counts == {"account": 2}


def test_passes_plain_text_through_untouched():
    text = (
        "2026-12-13 회의. 주문번호 20261213, vLLM 0.10.2, batch=32, "
        "pi=3.14159, latency 120ms, IP 192.168.0.1"
    )
    result = pii_mask.mask_text(text)
    assert result.text == text
    assert result.total == 0


def test_masks_several_kinds_in_one_sentence():
    result = pii_mask.mask_text(
        "김 고객 900101-1234567, 010-1234-5678, 계좌 110-123-456789"
    )
    assert result.counts == {"rrn": 1, "phone": 1, "account": 1}
    assert result.total == 3
    assert "900101-1234567" not in result.text
    assert "010-1234-5678" not in result.text
    assert "110-123-456789" not in result.text


def test_mask_payload_walks_strings_and_keeps_keys():
    payload = {
        "model": "Qwen2.5-7B-Instruct-AWQ",
        "messages": [
            {"role": "system", "content": "상담원입니다."},
            {"role": "user", "content": "제 번호는 010-1234-5678이고 계좌는 110-123-456789"},
        ],
        "temperature": 0,
    }
    masked, counts = pii_mask.mask_payload(payload)
    assert masked["model"] == payload["model"]
    assert set(masked["messages"][0].keys()) == {"role", "content"}
    assert masked["messages"][1]["content"].endswith("계좌는 110-***-***789")
    assert counts == {"phone": 1, "account": 1}
    assert payload["messages"][1]["content"].endswith("계좌는 110-123-456789")  # 원본 불변
