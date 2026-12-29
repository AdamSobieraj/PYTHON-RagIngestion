"""PII masking — pure logic, zero infrastructure imports (observability/).

Applied as a structlog processor (see ``logging_setup.py``) so that PII and
secrets never reach logs, analytics, or error trackers (CLAUDE.md rule).

Policy (conservative, predictable):
- e-mails: first char of the local part kept, rest masked (``j***@domain``).
- IBAN: first 4 and last 4 chars kept, middle masked.
- long digit runs (PESEL 11, NIP 10, phones 9+, account numbers): runs of
  >= 9 digits keep only the last 4; shorter runs (e.g. ISO dates ``2024-12-27``)
  are left alone.
- secret key/value pairs (``api_key=...``, ``password: ...``) and Bearer
  tokens: the value is fully masked.
"""

import re

__all__ = [
    "mask_email",
    "mask_iban",
    "mask_long_numbers",
    "mask_secret_values",
    "mask_text",
]

_EMAIL_RE = re.compile(r"\b(?P<local>[A-Za-z0-9._%+-]+)@(?P<domain>[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,}\b")
# Runs of digits possibly interleaved with spaces/dashes/parens/plus
# (covers "+48 22 123 45 67", "123-456-789", PESEL, NIP, account numbers).
_DIGIT_RUN_RE = re.compile(r"(?<!\d)(?:\+?\d[\d ()-]{7,}\d)(?!\d)")
# The value alternative keeps a leading "bearer" scheme visible (not secret);
# the negative lookahead stops the KV branch from eating it as a plain value.
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret|token|password|passwd|pwd|authorization|credential)"
    r"(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|(?!bearer\b)\S+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_MIN_DIGITS = 9  # below this a run is treated as data (dates, refs), not an ID


def mask_email(text: str) -> str:
    """``jan.kowalski@example.com`` -> ``j***@example.com`` (domain kept)."""
    return _EMAIL_RE.sub(lambda m: f"{m.group('local')[0]}***@{m.group('domain')}", text)


def mask_iban(text: str) -> str:
    """Keeps the first 4 and last 4 chars; masks the middle."""

    def repl(m: re.Match[str]) -> str:
        value = m.group(0).replace(" ", "")
        return f"{value[:4]}{'*' * (len(value) - 8)}{value[-4:]}"

    return _IBAN_RE.sub(repl, text)


def mask_long_numbers(text: str) -> str:
    """Masks digit runs of >= 9 digits, keeping the last 4 (PESEL/NIP/phone)."""

    def repl(m: re.Match[str]) -> str:
        run = m.group(0)
        digits = re.sub(r"\D", "", run)
        if len(digits) < _MIN_DIGITS:
            return run
        return "*" * (len(digits) - 4) + digits[-4:]

    return _DIGIT_RUN_RE.sub(repl, text)


def mask_secret_values(text: str) -> str:
    """Masks values of secret-looking keys and Bearer tokens."""
    text = _SECRET_KV_RE.sub(r"\1\2***", text)
    return _BEARER_RE.sub(r"\1***", text)


def mask_text(text: str) -> str:
    """Applies every masker in a safe order (IBAN before digit runs)."""
    text = mask_email(text)
    text = mask_iban(text)
    text = mask_long_numbers(text)
    text = mask_secret_values(text)
    return text
