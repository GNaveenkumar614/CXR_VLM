"""The tables that answer the pilot's questions. Descriptive only: not results for the paper."""
import numpy as np
import pandas as pd

from boxtrust.claims.rules import SentenceLabeller, label_sentence
from boxtrust.claims.verdict import DISPUTED, FALSE, TRUE
from boxtrust.config import GateConfig
from boxtrust.evaluation.metrics import auroc
from boxtrust.findings import FINDINGS


def claim_counts(claims: pd.DataFrame, verdict_column="verdict") -> pd.DataFrame:
    """Question 1: how many true, false and disputed claims does the model make per finding?"""
    counts = pd.crosstab(claims["finding"], claims[verdict_column])
    return counts.reindex(index=FINDINGS, columns=[TRUE, FALSE, DISPUTED], fill_value=0)


def passes_gate(counts: pd.DataFrame, gate: GateConfig) -> tuple[bool, list[str]]:
    """Pre-set pilot rule, and the findings that have enough claims of both kinds."""
    enough = (counts[TRUE] >= gate.min_claims) & (counts[FALSE] >= gate.min_claims)
    usable = counts.index[enough].tolist()
    return len(usable) >= gate.min_findings, usable


def signal_table(claims: pd.DataFrame, verdict_column="verdict") -> pd.DataFrame:
    """Question 2: how well does each signal separate true from false claims of the same finding?"""
    rows = []
    for finding in FINDINGS:
        c = claims[(claims["finding"] == finding) & claims[verdict_column].isin([TRUE, FALSE])]
        is_true = (c[verdict_column] == TRUE).to_numpy()
        rows.append({
            "finding": finding, "n_true": int(is_true.sum()), "n_false": int((~is_true).sum()),
            "box_rate_true": _share(c["has_box"][is_true]), "box_rate_false": _share(c["has_box"][~is_true]),
            "auc_has_box": auroc(c["has_box"], is_true),
            "auc_word_prob": auroc(c["min_word_prob"], is_true),
            "auc_box_consistency": auroc(c["report_vs_direct_iou"], is_true)})
    return pd.DataFrame(rows).set_index("finding")


def direct_question_table(records: list[dict], votes: pd.DataFrame) -> pd.DataFrame:
    """When asked directly, how often does the model box findings that are present or absent?"""
    answers = [(a["finding"], int(votes.at[r["image_id"], a["finding"]]), bool(a["boxes"]))
               for r in records if r["ok"] for a in r["asked"]]
    answers = pd.DataFrame(answers, columns=["finding", "votes", "boxed"])
    rows = {}
    for finding in FINDINGS:
        of_finding = answers[answers["finding"] == finding]
        present, absent = of_finding[of_finding["votes"] >= 2], of_finding[of_finding["votes"] == 0]
        rows[finding] = {"n_present": len(present), "n_absent": len(absent),
                         "box_rate_present": _share(present["boxed"]), "box_rate_absent": _share(absent["boxed"])}
    return pd.DataFrame.from_dict(rows, orient="index")


def sentences_to_check(records: list[dict], labeller: SentenceLabeller = label_sentence) -> pd.DataFrame:
    """Every different sentence with its automatic label and an empty column for manual correction."""
    rows = [{"image_id": r["image_id"], "sentence": s["sentence"], "n_boxes": len(s["boxes"]),
             "rule_label": "; ".join(f"{f}: {label}" for f, label in labeller(s["sentence"]).items()),
             "correct_label": ""}
            for r in records if r["ok"] for s in r["sentences"]]
    columns = ["image_id", "sentence", "n_boxes", "rule_label", "correct_label"]
    return pd.DataFrame(rows, columns=columns).drop_duplicates("sentence")


def _share(flags: pd.Series) -> float:
    return float(np.mean(flags)) if len(flags) else float("nan")
