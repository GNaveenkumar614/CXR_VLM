"""One row per claim, with its verdict and every signal that might predict the verdict."""
import numpy as np
import pandas as pd

from boxtrust.claims.rules import POSITIVE, SentenceLabeller, label_sentence
from boxtrust.claims.verdict import judge
from boxtrust.data.labels import reader_boxes
from boxtrust.findings import FINDINGS
from boxtrust.geometry import mean_overlap, mean_pairwise_overlap, union_iou, width_overlap

COLUMNS = ["image_id", "finding", "sentence", "votes", "verdict", "verdict_lenient",
           # signals: available without any radiologist
           "has_box", "n_boxes", "min_word_prob", "direct_has_box", "report_vs_direct_iou",
           # scoring only: these use the readers' boxes and must never enter a trust signal
           "iou_with_readers", "width_overlap_with_readers", "reader_agreement"]


def build_claims(records: list[dict], labels: pd.DataFrame, votes: pd.DataFrame,
                 labeller: SentenceLabeller = label_sentence) -> pd.DataFrame:
    """A claim is one (image, finding) pair that the report states as present.

    Several sentences about the same finding form one claim: their boxes are pooled and the
    lowest word probability is used.
    """
    good = [r for r in records if r["ok"]]
    image_labels = dict(tuple(labels[labels["image_id"].isin([r["image_id"] for r in good])].groupby("image_id")))
    rows = []
    for record in good:
        stated = [(s, labeller(s["sentence"])) for s in record["sentences"]]
        for finding in FINDINGS:
            sentences = [s for s, found in stated if found.get(finding) == POSITIVE]
            if sentences:
                rows.append(_claim(record, finding, sentences, image_labels[record["image_id"]],
                                   votes.loc[record["image_id"]]))
    return pd.DataFrame(rows, columns=COLUMNS)


def _claim(record, finding, sentences, image_labels, image_votes) -> dict:
    boxes = [b for s in sentences for b in s["boxes"]]
    direct = next((a for a in record["asked"] if a["finding"] == finding), None)
    readers = list(reader_boxes(image_labels, finding, record["width"], record["height"]).values())
    return {
        "image_id": record["image_id"], "finding": finding,
        "sentence": " ".join(s["sentence"] for s in sentences),
        "votes": int(image_votes[finding]),
        "verdict": judge(finding, image_votes), "verdict_lenient": judge(finding, image_votes, lenient=True),
        "has_box": bool(boxes), "n_boxes": len(boxes),
        "min_word_prob": min((p for s in sentences for p in s["word_probs"]), default=np.nan),
        "direct_has_box": bool(direct["boxes"]) if direct else None,
        "report_vs_direct_iou": union_iou(boxes, direct["boxes"]) if boxes and direct else np.nan,
        "iou_with_readers": mean_overlap(boxes, readers),
        "width_overlap_with_readers": mean_overlap(boxes, readers, overlap=width_overlap),
        "reader_agreement": mean_pairwise_overlap(readers)}
