"""Unit tests for the pure-logic surface of Config (config_loader).

The singleton is intentionally bypassed (``object.__new__``) so that no
YAML files, environment variables or CLI arguments are loaded and the
tests stay deterministic.
"""

import os
import sys

import pytest

from rag_ingestion.config_loader import Config


@pytest.fixture
def cfg():
    c = object.__new__(Config)  # skip __new__ -> no _load_config side effects
    c._data = {}
    return c


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Make APP__* / APP_PROFILE / S3_BUCKET env state deterministic."""
    for key in [k for k in os.environ if k.startswith("APP")]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    return monkeypatch


def set_argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["prog", *args])


# ---------------------------------------------------------------------------
# _merge_dicts
# ---------------------------------------------------------------------------


def test_merge_dicts_recursive(cfg):
    base = {"a": {"x": 1, "y": 2}, "b": 10}
    override = {"a": {"y": 99, "z": 3}, "c": [1, 2]}
    cfg._merge_dicts(base, override)
    assert base == {"a": {"x": 1, "y": 99, "z": 3}, "b": 10, "c": [1, 2]}


def test_merge_dicts_replaces_dict_with_scalar(cfg):
    base = {"a": {"x": 1}}
    cfg._merge_dicts(base, {"a": 5})
    assert base["a"] == 5


def test_merge_dicts_empty_override_is_noop(cfg):
    base = {"a": 1}
    cfg._merge_dicts(base, {})
    assert base == {"a": 1}


# ---------------------------------------------------------------------------
# get (dot notation)
# ---------------------------------------------------------------------------


def test_get_dot_notation(cfg):
    cfg._data = {"vector_db": {"collection_name": "prod", "depth": {"hits": 4}}}
    assert cfg.get("vector_db.collection_name") == "prod"
    assert cfg.get("vector_db.depth.hits") == 4


def test_get_missing_key_returns_default(cfg):
    cfg._data = {"vector_db": {}}
    assert cfg.get("vector_db.missing") is None
    assert cfg.get("no.such.path", "fallback") == "fallback"


def test_get_path_through_scalar_returns_default(cfg):
    cfg._data = {"a": 1}
    assert cfg.get("a.b", "d") == "d"


# ---------------------------------------------------------------------------
# _apply_env_overrides
# ---------------------------------------------------------------------------


def test_env_override_deep_key(cfg, clean_env):
    clean_env.setenv("APP__VECTOR_DB__COLLECTION_NAME", "from-env")
    cfg._data = {"vector_db": {"collection_name": "old"}}
    cfg._apply_env_overrides()
    assert cfg.get("vector_db.collection_name") == "from-env"


def test_env_override_creates_missing_sections(cfg, clean_env):
    clean_env.setenv("APP__NEW__SECTION__KEY", "v")
    cfg._apply_env_overrides()
    assert cfg.get("new.section.key") == "v"


def test_env_override_keys_are_lowercased(cfg, clean_env):
    clean_env.setenv("APP__MySection__MyKey", "v")
    cfg._apply_env_overrides()
    assert cfg.get("mysection.mykey") == "v"


def test_s3_bucket_env_override(cfg, clean_env):
    clean_env.setenv("S3_BUCKET", "bkt")
    cfg._apply_env_overrides()
    assert cfg.get("s3.bucket") == "bkt"


def test_no_env_means_no_overrides(cfg, clean_env):
    cfg._data = {"vector_db": {"collection_name": "kept"}}
    cfg._apply_env_overrides()
    assert cfg.get("vector_db.collection_name") == "kept"
    assert "s3" not in cfg._data


# ---------------------------------------------------------------------------
# _determine_profile
# ---------------------------------------------------------------------------


def test_profile_from_cli(monkeypatch, cfg, clean_env):
    set_argv(monkeypatch, "--prof", "prod")
    assert cfg._determine_profile() == "prod"


def test_profile_from_env(monkeypatch, cfg, clean_env):
    set_argv(monkeypatch)
    clean_env.setenv("APP_PROFILE", "dev")
    assert cfg._determine_profile() == "dev"


def test_cli_profile_beats_env(monkeypatch, cfg, clean_env):
    set_argv(monkeypatch, "--profile", "prod")
    clean_env.setenv("APP_PROFILE", "dev")
    assert cfg._determine_profile() == "prod"


def test_profile_defaults(monkeypatch, cfg, clean_env):
    set_argv(monkeypatch)
    assert cfg._determine_profile() == "default"


def test_profile_parser_ignores_unknown_flags(monkeypatch, cfg, clean_env):
    set_argv(monkeypatch, "--bucket", "x", "--prof", "staging")
    assert cfg._determine_profile() == "staging"


# ---------------------------------------------------------------------------
# _apply_cli_overrides
# ---------------------------------------------------------------------------


def test_cli_collection_and_bucket_overrides(monkeypatch, cfg):
    set_argv(monkeypatch, "--collection-name", "ci", "--bucket", "bkt", "--unrelated", "1")
    cfg._apply_cli_overrides()
    assert cfg.get("vector_db.collection_name") == "ci"
    assert cfg.get("s3.bucket") == "bkt"


def test_cli_overrides_create_sections(monkeypatch, cfg):
    set_argv(monkeypatch, "--bucket", "only-bucket")
    cfg._apply_cli_overrides()
    assert cfg.get("s3.bucket") == "only-bucket"
    assert "vector_db" not in cfg._data


def test_no_cli_flags_leaves_data_untouched(monkeypatch, cfg):
    set_argv(monkeypatch)
    cfg._data = {"keep": True}
    cfg._apply_cli_overrides()
    assert cfg._data == {"keep": True}


# ---------------------------------------------------------------------------
# _load_yaml
# ---------------------------------------------------------------------------


def test_load_yaml_parses_file(cfg, tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("a:\n  b: 1\nc: x\n", encoding="utf-8")
    assert cfg._load_yaml(str(path)) == {"a": {"b": 1}, "c": "x"}


def test_load_yaml_missing_file_returns_empty(cfg, tmp_path):
    assert cfg._load_yaml(str(tmp_path / "nope.yaml")) == {}


def test_load_yaml_empty_file_returns_empty(cfg, tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert cfg._load_yaml(str(path)) == {}


def test_load_yaml_invalid_yaml_returns_empty(cfg, tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("a: [unterminated\n", encoding="utf-8")
    assert cfg._load_yaml(str(path)) == {}
