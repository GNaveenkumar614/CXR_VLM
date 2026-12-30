from dataclasses import replace

import pytest
import yaml

from boxtrust.config import load_config
from conftest import ROOT

RAW = yaml.safe_load((ROOT / "configs" / "pilot.yaml").read_text(encoding="utf-8"))


def load(tmp_path, raw):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(path)


def test_pilot_config_loads(config):
    assert (config.name, config.sample.per_finding, config.model.id) == ("pilot", 25, "microsoft/maira-2")


@pytest.mark.parametrize("change,message", [
    ({"seeed": 1}, "unknown"),
    ({"sample": {"per_finding": 25}}, "missing"),
    ({"sample": {"per_finding": "25", "n_normal": 65}}, "sample.per_finding: expected int"),
    ({"sample": {"per_finding": True, "n_normal": 65}}, "expected int"),
    ({"sample": None}, "expected a group"),
])
def test_mistakes_in_a_config_are_rejected(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load(tmp_path, {**RAW, **change})


def test_settings_id_changes_only_with_settings_that_affect_the_output(config):
    same = replace(config, sample=replace(config.sample, per_finding=5), run=replace(config.run, max_hours=1.0))
    assert same.settings_id() == config.settings_id()
    assert replace(config, seed=1).settings_id() != config.settings_id()
    assert replace(config, model=replace(config.model, load_in_8bit=True)).settings_id() != config.settings_id()
