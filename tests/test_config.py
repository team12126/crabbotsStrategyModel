import pytest

from frctrack.config import ConfigError, load_config


def test_repo_config_loads():
    cfg = load_config("config.yaml")
    assert cfg.harvest.years == (2005, 2026)
    assert cfg.data.is_absolute()


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("paths: {data: d, runs: r}\nharvest: {yearz: [1, 2]}\n")
    with pytest.raises(ConfigError, match="yearz"):
        load_config(p)
