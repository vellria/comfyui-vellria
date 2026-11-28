import json

import pytest

from vellria_comfy import config


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"api_key": "vll_from_config", "base_url": "https://cfg.test/"}))
    return path


def test_env_wins_over_config_and_node(monkeypatch, cfg):
    monkeypatch.setenv("VELLRIA_API_KEY", "vll_from_env")
    assert config.resolve_api_key("vll_from_node", cfg) == "vll_from_env"


def test_config_wins_over_node(monkeypatch, cfg):
    monkeypatch.delenv("VELLRIA_API_KEY", raising=False)
    assert config.resolve_api_key("vll_from_node", cfg) == "vll_from_config"


def test_node_key_used_last(monkeypatch, tmp_path):
    monkeypatch.setenv("VELLRIA_API_KEY", "   ")
    assert config.resolve_api_key(" vll_from_node ", tmp_path / "none.json") == "vll_from_node"


def test_missing_key_raises_with_help(monkeypatch, tmp_path):
    monkeypatch.delenv("VELLRIA_API_KEY", raising=False)
    with pytest.raises(config.MissingAPIKey) as exc:
        config.resolve_api_key("", tmp_path / "none.json")
    assert "VELLRIA_API_KEY" in str(exc.value)
    assert config.API_KEYS_URL in str(exc.value)


def test_malformed_config_is_reported(monkeypatch, tmp_path):
    monkeypatch.delenv("VELLRIA_API_KEY", raising=False)
    bad = tmp_path / "config.json"
    bad.write_text("{not json")
    with pytest.raises(RuntimeError, match="config.json"):
        config.resolve_api_key(None, bad)


def test_base_url_order(monkeypatch, cfg, tmp_path):
    monkeypatch.delenv("VELLRIA_BASE_URL", raising=False)
    assert config.resolve_base_url(tmp_path / "none.json") == "https://vellria.com"
    assert config.resolve_base_url(cfg) == "https://cfg.test"
    monkeypatch.setenv("VELLRIA_BASE_URL", "https://env.test/")
    assert config.resolve_base_url(cfg) == "https://env.test"
