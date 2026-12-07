"""Tests for guards/pii.py: redact real PII, keep everything the agent needs."""
import pytest

from guards.pii import luhn_valid, pii_kinds, redact, verhoeff_check_digit, verhoeff_valid


def make_aadhaar(first_eleven: str) -> str:
    """A 12-digit number with a correct Verhoeff check digit (sample data, not a real person)."""
    return first_eleven + verhoeff_check_digit(first_eleven)


def test_luhn_known_values():
    assert luhn_valid("4111111111111111")
    assert luhn_valid("5555555555554444")
    assert not luhn_valid("4111111111111112")


def test_verhoeff_round_trip():
    number = make_aadhaar("23412341234")
    assert verhoeff_valid(number)
    wrong_last = number[:-1] + str((int(number[-1]) + 1) % 10)
    assert not verhoeff_valid(wrong_last)


def test_card_with_valid_luhn_is_redacted():
    result = redact("my card is 4111 1111 1111 1111 please refund")
    assert result.text == "my card is [card_number] please refund"
    assert result.kinds["card_number"] == 1


def test_sixteen_digits_failing_luhn_are_kept():
    # e.g. a courier tracking number: useful to the agent, not a card.
    result = redact("tracking 4111 1111 1111 1112")
    assert "4111 1111 1111 1112" in result.text
    assert not result.found


def test_aadhaar_with_valid_checksum_is_redacted():
    number = make_aadhaar("23412341234")
    spaced = f"{number[:4]} {number[4:8]} {number[8:]}"
    result = redact(f"aadhaar {spaced}")
    assert result.text == "aadhaar [aadhaar]"


def test_twelve_digit_invoice_number_is_kept():
    number = make_aadhaar("23412341234")
    invoice = number[:-1] + str((int(number[-1]) + 1) % 10)     # checksum now wrong
    assert invoice in redact(f"invoice {invoice}").text


def test_aadhaar_never_starts_with_0_or_1():
    number = make_aadhaar("13412341234")
    assert number in redact(number).text


@pytest.mark.parametrize("text, kind", [
    ("mail me at ravi.k@example.co.in", "email"),
    ("pay to ravi@okhdfcbank", "upi_id"),
    ("pay to ravi@ybl", "upi_id"),
    ("PAN ABCDE1234F", "pan"),
    ("call 98290 12345", "phone"),
    ("call +91 9829012345", "phone"),
    ("my otp is 482913", "secret"),
    ("password: hunter2", "secret"),
    ("key sk-abcdefghijklmnop1234", "api_key"),  # secret-scan: ignore
])
def test_each_kind(text, kind):
    result = redact(text)
    assert f"[{kind}]" in result.text
    assert result.kinds[kind] == 1


def test_things_the_agent_needs_are_kept():
    text = "ORD-100001: running shoes, Rs 2,499, delivered in Jaipur on 2 December, 7 days return"
    assert redact(text).text == text


def test_hindi_with_pii():
    result = redact("मेरा नंबर 9829012345 है और email ravi@example.com")
    assert result.text == "मेरा नंबर [phone] है और email [email]"


def test_kinds_never_contain_values():
    result = redact("card 4111 1111 1111 1111 and ravi@example.com")
    assert set(result.kinds) == {"card_number", "email"}
    assert "4111" not in repr(result.kinds)
    assert pii_kinds("card 4111 1111 1111 1111") == ["card_number"]


def test_redaction_is_idempotent():
    once = redact("card 4111 1111 1111 1111, call 9829012345").text
    assert redact(once).text == once
    assert not redact(once).found
