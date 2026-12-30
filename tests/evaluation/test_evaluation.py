import numpy as np
import pandas as pd
import pytest

from boxtrust.config import GateConfig
from boxtrust.data.labels import COLUMNS
from boxtrust.evaluation.agreement import reader_agreement_table
from boxtrust.evaluation.metrics import auroc
from boxtrust.evaluation.pilot_tables import (
    claim_counts,
    direct_question_table,
    passes_gate,
    sentences_to_check,
    signal_table,
)
from boxtrust.findings import FINDINGS


def test_auroc():
    assert auroc([3, 2, 1, 0], [1, 1, 0, 0]) == 1
    assert auroc([1, 1], [1, 0]) == .5
    assert auroc([np.nan, 2, 1], [1, 1, 0]) == 1
    assert np.isnan(auroc([1], [1]))


def test_reader_agreement_by_hand():
    rows = [("a", "Cardiomegaly", "R1", 0, 0, 1000, 800), ("a", "Cardiomegaly", "R2", 0, 300, 1000, 500),
            ("b", "Cardiomegaly", "R1", 0, 0, 10, 10),  # one reader only: nothing to compare
            ("c", "Pleural effusion", "R1", 1, 1, 5, 5), ("c", "Pleural effusion", "R2", 1, 1, 5, 5)]
    table = reader_agreement_table(pd.DataFrame(rows, columns=COLUMNS))
    assert list(table.index) == list(FINDINGS)
    assert table.loc["Cardiomegaly"].tolist() == pytest.approx([1, .25, 1, 1])
    assert table.loc["Pleural effusion"].tolist() == pytest.approx([1, 1, 0, 1])


def make_claims():
    rows = [("Cardiomegaly", "true", True, .9, .8), ("Cardiomegaly", "true", True, .8, .7),
            ("Cardiomegaly", "false", False, .3, np.nan), ("Cardiomegaly", "disputed", True, .1, .1)]
    return pd.DataFrame(rows, columns=["finding", "verdict", "has_box", "min_word_prob", "report_vs_direct_iou"])


def test_counts_and_signals_use_true_and_false_claims_only():
    counts = claim_counts(make_claims())
    assert counts.loc["Cardiomegaly"].tolist() == [2, 1, 1] and counts.loc["Atelectasis"].sum() == 0
    row = signal_table(make_claims()).loc["Cardiomegaly"]
    assert (row["n_true"], row["n_false"], row["box_rate_true"], row["box_rate_false"]) == (2, 1, 1, 0)
    assert row["auc_has_box"] == row["auc_word_prob"] == 1 and np.isnan(row["auc_box_consistency"])


def test_gate_needs_enough_claims_of_both_kinds():
    counts = pd.DataFrame({"true": [10, 10, 10, 10, 3], "false": [10, 12, 30, 10, 50]}, index=list("abcde"))
    gate = GateConfig(min_claims=10, min_findings=4)
    assert passes_gate(counts, gate) == (True, list("abcd"))
    assert passes_gate(counts.iloc[1:], gate) == (False, list("bcd"))


def test_direct_questions_split_by_truth_and_skip_disputed():
    votes = pd.DataFrame({"Atelectasis": [3, 0, 1]}, index=list("abc"))
    records = [{"image_id": i, "ok": True, "asked": [{"finding": "Atelectasis", "boxes": boxes}]}
               for i, boxes in [("a", [(0, 0, 1, 1)]), ("b", []), ("c", [(0, 0, 1, 1)])]]
    row = direct_question_table([*records, {"image_id": "d", "ok": False}], votes).loc["Atelectasis"]
    assert row.tolist() == [1, 1, 1, 0]


def test_sentences_to_check_lists_each_sentence_once():
    record = {"image_id": "a", "ok": True, "sentences": [{"sentence": "Small effusion.", "boxes": []}] * 2}
    table = sentences_to_check([record])
    assert table["rule_label"].tolist() == ["Pleural effusion: positive"] and table["correct_label"].tolist() == [""]
