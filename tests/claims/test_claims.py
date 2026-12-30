import numpy as np
import pandas as pd
import pytest

from boxtrust.claims.table import build_claims
from boxtrust.claims.verdict import judge
from boxtrust.data.labels import COLUMNS, count_reader_votes
from boxtrust.findings import FINDINGS


def test_verdict_strict_and_lenient():
    votes = {"Lung Opacity": 0, "Consolidation": 3, "Cardiomegaly": 1}
    assert judge("Lung Opacity", votes) == "false"
    assert judge("Lung Opacity", votes, lenient=True) == "true"
    assert judge("Cardiomegaly", votes) == judge("Cardiomegaly", votes, lenient=True) == "disputed"


def sentence(text, boxes=(), word_probs=(.9,)):
    return {"sentence": text, "boxes": list(boxes), "word_probs": list(word_probs), "box_probs": []}


def test_claims_table_by_hand():
    whole, flat = (0, 0, 1000, 800), (0, 300, 1000, 500)
    labels = pd.DataFrame([("a", "Cardiomegaly", "R1", *whole), ("a", "Cardiomegaly", "R2", *flat),
                           ("a", "No finding", "R3", *[np.nan] * 4)], columns=COLUMNS)
    votes = count_reader_votes(labels).reindex(columns=FINDINGS, fill_value=0)
    normalised = (0, 0, 1, .8)
    record = {"image_id": "a", "ok": True, "width": 1000, "height": 1000, "sentences": [
        sentence("The heart is enlarged.", [normalised], [.9, .4]),
        sentence("Moderate cardiomegaly.", [], [.7]),
        sentence("Small right pleural effusion."),
        sentence("No consolidation.")],
        "asked": [{"finding": "Cardiomegaly", "boxes": [(0, 0, .5, .8)]}]}

    claims = build_claims([record, {"image_id": "b", "ok": False}], labels, votes).set_index("finding")
    assert list(claims.index) == ["Cardiomegaly", "Pleural effusion"]  # two sentences about the heart, one claim
    heart, effusion = claims.loc["Cardiomegaly"], claims.loc["Pleural effusion"]
    assert (heart["verdict"], heart["votes"], heart["n_boxes"], heart["min_word_prob"]) == ("true", 2, 1, .4)
    assert heart["report_vs_direct_iou"] == pytest.approx(.5)
    assert heart["iou_with_readers"] == pytest.approx((1 + .25) / 2)
    assert heart["width_overlap_with_readers"] == pytest.approx(1)
    assert heart["reader_agreement"] == pytest.approx(.25)
    assert effusion["verdict"] == "false" and not effusion["has_box"] and effusion["direct_has_box"] is None
    assert np.isnan(effusion["report_vs_direct_iou"]) and np.isnan(effusion["iou_with_readers"])


def test_another_labeller_can_be_plugged_in(labels):
    votes = count_reader_votes(labels)
    record = {"image_id": labels["image_id"].iloc[0], "ok": True, "width": 100, "height": 100,
              "sentences": [sentence("anything")], "asked": []}
    claims = build_claims([record], labels, votes, labeller=lambda s: {"Atelectasis": "positive"})
    assert claims["finding"].tolist() == ["Atelectasis"]
