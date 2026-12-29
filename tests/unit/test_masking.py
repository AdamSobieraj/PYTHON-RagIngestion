"""Unit tests for PII masking (observability/masking.py — pure logic)."""

from rag_ingestion.observability.masking import (
    mask_email,
    mask_iban,
    mask_long_numbers,
    mask_secret_values,
    mask_text,
)

# ---------------------------------------------------------------------------
# E-mails
# ---------------------------------------------------------------------------


def test_email_local_part_masked_domain_kept():
    assert mask_email("contact: jan.kowalski@example.com done") == "contact: j***@example.com done"


def test_email_multiple():
    out = mask_email("a@x.pl and b@y.pl")
    assert out == "a***@x.pl and b***@y.pl"


# ---------------------------------------------------------------------------
# IBAN
# ---------------------------------------------------------------------------


def test_iban_masked_keeps_head_and_tail():
    out = mask_iban("PL61 1090 1014 0000 0712 1981 2874")
    assert out.startswith("PL61")
    assert out.endswith("2874")
    assert "*" in out
    assert "1090" not in out


def test_iban_without_spaces():
    out = mask_iban("PL61109010140000071219812874")
    assert out == "PL61" + "*" * 20 + "2874"


# ---------------------------------------------------------------------------
# Long digit runs (PESEL / NIP / phones)
# ---------------------------------------------------------------------------


def test_pesel_masked():
    assert mask_long_numbers("PESEL: 44051401410 end") == "PESEL: *******1410 end"


def test_phone_with_separators_masked():
    out = mask_long_numbers("tel +48 22 123 45 67")
    assert "22" not in out
    assert out.endswith("4567")


def test_short_digit_run_not_masked():
    # ISO date has only 8 digits — below the threshold, must stay intact
    assert mask_long_numbers("date 2024-12-27 report") == "date 2024-12-27 report"


def test_nip_masked():
    assert mask_long_numbers("NIP 1234567890") == "NIP ******7890"


# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------


def test_secret_kv_masked():
    assert mask_secret_values("login failed api_key=sk-1234567890abcdef") == (
        "login failed api_key=***"
    )
    assert mask_secret_values("password: postgres_metrics_password") == "password: ***"
    assert mask_secret_values("TOKEN = 'abc123xyz'") == "TOKEN = ***"


def test_bearer_token_masked():
    assert mask_secret_values("Authorization: Bearer abcdef1234567890.zz") == (
        "Authorization: Bearer ***"
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def test_mask_text_combines_all_maskers():
    line = (
        "user jan@corp.pl IBAN PL61109010140000071219812874 PESEL 44051401410 "
        "api_key=supersecret123 token=abc"
    )
    out = mask_text(line)
    assert "jan@corp.pl" not in out
    assert "j***@corp.pl" in out
    assert "44051401410" not in out
    assert "supersecret123" not in out
    assert "PL61109010140000071219812874" not in out
