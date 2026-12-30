from dataclasses import replace

import numpy as np
import pytest

from boxtrust.data.labels import count_reader_votes, find_competition_dir, load_labels
from boxtrust.data.sampling import select_pilot
from boxtrust.findings import FINDINGS
from boxtrust.inference.records import read_records
from boxtrust.inference.runner import findings_to_ask, run


class SimpleModel:
    """The smallest thing that satisfies the GroundedModel interface."""
    revision = "v1"

    def __init__(self, fail_on=()):
        self.calls, self.fail_on = 0, fail_on

    def report(self, image):
        self.calls += 1
        if self.fail_on == "all" or self.calls in self.fail_on:
            raise ValueError("boom")
        return {"raw_text": "", "truncated": False, "parser_agrees": True, "sentences": [
            {"sentence": "The heart is enlarged.", "boxes": [], "word_probs": [.5], "box_probs": []}]}

    def locate(self, image, phrase):
        return {"raw_text": phrase, "boxes": [], "box_probs": [], "truncated": False, "parser_agrees": True}


@pytest.fixture
def setup(kaggle, config):
    data = find_competition_dir(kaggle / "input")
    votes = count_reader_votes(load_labels(data / "train.csv"))
    ids = select_pilot(votes, per_finding=1, n_normal=3, seed=1)["image_id"]
    out = kaggle / "working" / "r.jsonl"

    def go(model, config=config, **kwargs):
        run(model, ids, votes, data / "train", out, config, **kwargs)
        return read_records(out)
    return go, ids, out


def test_run_resumes_without_repeating_images(setup):
    go, ids, _ = setup
    model = SimpleModel()
    assert len(go(model, limit=3)) == 3
    records = go(model)
    assert [r["image_id"] for r in records] == list(ids) and model.calls == len(ids)
    go(model)
    assert model.calls == len(ids)
    assert all(r["asked"][0]["finding"] == "Cardiomegaly" for r in records)  # every claim is also asked directly
    assert {(r["model_revision"], len(r["settings_id"]), len(r["code_version"])) for r in records} == {("v1", 12, 12)}


def test_one_bad_image_is_recorded_and_retried(setup):
    go, ids, _ = setup
    records = go(SimpleModel(fail_on=(2,)))
    assert [r["ok"] for r in records].count(False) == 1 and "boom" in records[1]["error"]
    assert all(r["ok"] for r in go(SimpleModel())) and len(records) == len(ids)


def test_broken_setup_stops_early_and_is_recorded(setup):
    go, _, out = setup
    with pytest.raises(RuntimeError, match="first 3 images all failed"):
        go(SimpleModel(fail_on="all"))
    assert [r["ok"] for r in read_records(out)] == [False] * 3


def test_time_limit(setup, config):
    go, _, _ = setup
    assert go(SimpleModel(), config=replace(config, run=replace(config.run, max_hours=0.0))) == []


def test_records_from_different_conditions_are_not_mixed(setup, config):
    go, _, _ = setup
    go(SimpleModel(), limit=1)
    with pytest.raises(ValueError, match="other settings"):
        go(SimpleModel(), config=replace(config, seed=7))
    other = SimpleModel()
    other.revision = "v2"
    with pytest.raises(ValueError, match="model revision"):
        go(other)


def test_findings_to_ask():
    votes = dict.fromkeys(FINDINGS, 0) | {"Atelectasis": 3, "Consolidation": 1, "Cardiomegaly": 3}
    asked = findings_to_ask(votes, {"Cardiomegaly"}, np.random.default_rng(0), n_absent=2)
    assert asked[:2] == ["Cardiomegaly", "Atelectasis"] and len(set(asked)) == 4
    assert "Consolidation" not in asked  # disputed findings are not used
