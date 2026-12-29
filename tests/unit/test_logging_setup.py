"""Unit tests for the central logging setup (observability/logging_setup.py)."""

import logging

from rag_ingestion.observability.logging_setup import setup_logging


def test_setup_logging_masks_pii_in_stdlib_records(capsys):
    setup_logging()
    logging.getLogger("test.pii").info("user jan.kowalski@example.com logged in")
    out = capsys.readouterr().out
    assert "jan.kowalski@example.com" not in out
    assert "j***@example.com" in out


def test_setup_logging_masks_secret_kv(capsys):
    setup_logging()
    logging.getLogger("test.secrets").info("connecting with api_key=sk-live-123456")
    out = capsys.readouterr().out
    assert "sk-live-123456" not in out
    assert "api_key=***" in out


def test_setup_logging_respects_level(capsys):
    setup_logging(level=logging.WARNING)
    logging.getLogger("test.level").info("should not appear")
    logging.getLogger("test.level").warning("should appear")
    out = capsys.readouterr().out
    assert "should not appear" not in out
    assert "should appear" in out


def test_setup_logging_is_idempotent(capsys):
    setup_logging()
    setup_logging()
    logger = logging.getLogger()
    assert len(logger.handlers) == 1
