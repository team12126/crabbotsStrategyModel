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


def test_environment_says_where_the_data_and_results_live(tmp_path, monkeypatch):
    """An installed app keeps its data and results in the user's folders and tells every step where."""
    monkeypatch.setenv("FRCTRACK_DATA", str(tmp_path / "mine"))
    monkeypatch.setenv("FRCTRACK_RUNS", str(tmp_path / "mine" / "runs"))
    cfg = load_config("config.yaml")
    assert cfg.paths.data == tmp_path / "mine" and cfg.paths.runs == tmp_path / "mine" / "runs"
    monkeypatch.delenv("FRCTRACK_DATA")
    monkeypatch.delenv("FRCTRACK_RUNS")
    assert load_config("config.yaml").paths.data != tmp_path / "mine"
