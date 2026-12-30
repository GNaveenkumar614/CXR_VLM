"""Model-independent logic for the MAIRA-2 pilot: data selection, DICOM rendering,
output parsing, claim labelling, box geometry and summary statistics.

Nothing here needs a GPU, so all of it is covered by tests/test_pilot_utils.py.
Boxes are (x_min, y_min, x_max, y_max), normalised to [0, 1], origin top-left.
"""
import json
import os
import re

import numpy as np
import pandas as pd

# Finding name in the VinBigData train.csv -> phrase used when asking MAIRA-2 directly.
FINDINGS = {
    "Cardiomegaly": "Cardiomegaly.",
    "Pleural effusion": "Pleural effusion.",
    "Consolidation": "Consolidation.",
    "Atelectasis": "Atelectasis.",
    "Lung Opacity": "Lung opacity.",
    "Nodule/Mass": "Lung nodule or mass.",
    "Pleural thickening": "Pleural thickening.",
}
NO_FINDING = "No finding"

# "Opacity" is a broad word: a report may say it for a consolidation. The lenient
# reading accepts these labels as support for a "Lung Opacity" claim.
LENIENT_SUPPORT = {
    "Lung Opacity": ["Lung Opacity", "Consolidation", "Infiltration", "Atelectasis", "Nodule/Mass"],
}


# ---------------------------------------------------------------- data selection
def find_competition_dir(root="/kaggle/input", slug="vinbigdata-chest-xray-abnormalities-detection"):
    """Locate the folder holding train.csv and train/ without walking 18,000 files."""
    for path in (os.path.join(root, slug), os.path.join(root, "competitions", slug)):
        if os.path.isfile(os.path.join(path, "train.csv")) and os.path.isdir(os.path.join(path, "train")):
            return path
    raise FileNotFoundError(
        f"Competition data not found under {root}. In the notebook sidebar choose "
        "Add Input -> Competitions -> VinBigData Chest X-ray Abnormalities Detection.")


def reader_votes(train):
    """image_id x class table: how many different readers marked each class (0-3)."""
    pairs = train[["image_id", "class_name", "rad_id"]].drop_duplicates()
    return pairs.groupby(["image_id", "class_name"]).size().unstack(fill_value=0)


def select_pilot(votes, per_finding=25, n_normal=65, seed=2026):
    """Deterministic enriched sample: majority-positive images per finding, rarest finding
    first, plus images that all three readers called normal."""
    rng = np.random.default_rng(seed)
    majority = {f: sorted(votes.index[votes[f] >= 2]) for f in FINDINGS}
    chosen, picked = [], set()
    for f in sorted(FINDINGS, key=lambda name: len(majority[name])):
        have = sum(1 for i in picked if votes.at[i, f] >= 2)
        pool = [i for i in majority[f] if i not in picked]
        for i in rng.permutation(pool)[: max(0, per_finding - have)]:
            picked.add(i)
            chosen.append({"image_id": i, "selected_for": f})
    normal = sorted(votes.index[votes[NO_FINDING] == 3])
    for i in rng.permutation(normal)[:n_normal]:
        chosen.append({"image_id": i, "selected_for": NO_FINDING})
    out = pd.DataFrame(chosen)
    # Shuffled so that an interrupted run is still a balanced sample.
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def phrases_to_ask(votes_row, claimed, rng, n_absent=2):
    """Findings to ask about directly: every claimed one, one missed one, some absent ones."""
    claimed = [f for f in FINDINGS if f in claimed]
    missed = [f for f in FINDINGS if f not in claimed and votes_row[f] >= 2]
    absent = [f for f in FINDINGS if f not in claimed and votes_row[f] == 0]
    ask = list(claimed)
    ask += [str(x) for x in rng.permutation(missed)[:1]]
    ask += [str(x) for x in rng.permutation(absent)[:n_absent]]
    return ask


# ---------------------------------------------------------------- DICOM rendering
def render_dicom(path):
    """DICOM -> (8-bit RGB PIL image, metadata). Applies the stored display window if there
    is one, inverts MONOCHROME1 once, keeps the original size, never flips or crops."""
    import pydicom
    from PIL import Image
    try:
        from pydicom.pixels import apply_modality_lut, apply_voi_lut
    except ImportError:  # pydicom < 3
        from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
    ds = pydicom.dcmread(path)
    arr = apply_voi_lut(apply_modality_lut(ds.pixel_array, ds), ds).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected one greyscale frame, got shape {arr.shape}")
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        raise ValueError("image is constant")
    arr = (arr - lo) / (hi - lo)
    photometric = str(ds.PhotometricInterpretation)
    if photometric == "MONOCHROME1":
        arr = 1.0 - arr
    elif photometric != "MONOCHROME2":
        raise ValueError(f"unexpected photometric interpretation {photometric}")
    img = Image.fromarray((arr * 255).round().astype(np.uint8)).convert("RGB")
    meta = {"width": img.width, "height": img.height, "photometric": photometric,
            "has_window": "WindowCenter" in ds or "VOILUTSequence" in ds}
    return img, meta


# ---------------------------------------------------------------- MAIRA-2 output parsing
_OBJ = re.compile(r"<obj>(.*?)</obj>", re.S)
_BOX = re.compile(r"<box>\s*<x(\d+)>\s*<y(\d+)>\s*<x(\d+)>\s*<y(\d+)>\s*</box>")
_TAG = re.compile(r"<[^>]*>")
GRID = 100  # MAIRA-2 writes coordinates on a 100 x 100 grid


def parse_grounded(text):
    """Split a grounded report into sentences with crop-frame boxes and character spans.
    An unfinished final <obj> (truncated generation) is ignored."""
    out = []
    for m in _OBJ.finditer(text):
        body, start = m.group(1), m.start(1)
        cut = body.find("<box>")
        sentence_raw = body if cut < 0 else body[:cut]
        boxes = [tuple((int(v) + 0.5) / GRID for v in b) for b in _BOX.findall(body)]
        out.append({"sentence": _TAG.sub("", sentence_raw).strip(), "boxes": boxes,
                    "text_span": (start, start + len(sentence_raw)),
                    "box_span": None if cut < 0 else (start + cut, m.end(1))})
    return out


def token_char_ends(decode, ids):
    """Character position at which each generated token ends, by decoding growing prefixes."""
    ends, last = [], 0
    for k in range(1, len(ids) + 1):
        last = max(last, len(decode(ids[:k])))
        ends.append(last)
    return ends


def tokens_in_span(ends, span):
    """Indices of tokens that contribute at least one character inside span."""
    if span is None:
        return []
    start = 0
    keep = []
    for k, end in enumerate(ends):
        if end > start and end > span[0] and start < span[1]:
            keep.append(k)
        start = end
    return keep


# ---------------------------------------------------------------- claim labelling
# PILOT ONLY. A transparent rule set whose decisions are exported for manual review;
# the main study should use CheXbert.
_PATTERNS = {
    "Cardiomegaly": r"cardiomegaly|(?:heart|cardiac(?: silhouette| size| shadow| contour)?)\b[^.;,]*?\benlarged"
                    r"|enlarge(?:d|ment)(?: of)?(?: the)? (?:heart|cardiac)"
                    r"|(?:heart|cardiac)(?: silhouette)?(?: size)?[^.;,]*?\b(?:normal|unremarkable|borderline)",
    "Pleural effusion": r"(?<!pericardial )effusions?|pleural fluid|hydrothorax",
    "Consolidation": r"consolidat\w*",
    "Atelectasis": r"atelecta\w*|(?:lung|lobar|lobe) collapse|collapse of the[\w ]*(?:lung|lobe)",
    "Lung Opacity": r"opacit\w*|opacif\w*|infiltrat\w*|air ?-?space disease",
    "Nodule/Mass": r"nodul\w*|\bmass(?:es)?\b(?! effect)",
    "Pleural thickening": r"pleural(?: and parenchymal| apical)? (?:thickening|scarring)|thickening of the pleura",
}
_PATTERNS = {k: re.compile(v, re.I) for k, v in _PATTERNS.items()}
_BREAK = re.compile(r"[.;]|\bbut\b|\bhowever\b|\balthough\b|\bthough\b|, with\b", re.I)
_NEG_BEFORE = re.compile(r"\bno\b(?! (?:significant |interval )*change)|\bwithout\b|\bnegative for\b|\bfree of\b"
                         r"|\bclear of\b|\babsence of\b|\bnot (?:have|show|demonstrate)\b", re.I)
_NEG_AFTER = re.compile(r"\b(?:is|are|was|were|has|have)(?: been)? (?:not (?!excluded|entirely)|absent|resolved|cleared"
                        r"|excluded|ruled out)|\bnot (?:seen|identified|present|visuali[sz]ed|enlarged)", re.I)
_UNC_BEFORE = re.compile(r"\bmay\b|\bmight\b|\bcould\b|\bpossibl[ey]\b|\bquestionable\b|\bsuspicious for\b"
                         r"|\bcannot (?:exclude|rule out)\b|\bversus\b|\bvs\b", re.I)
_UNC_AFTER = re.compile(r"\b(?:cannot|can not|not)(?: be)?(?: entirely)? (?:excluded|ruled out)|\bis possible\b"
                        r"|\bare possible\b|\bis suspected\b", re.I)
_RANK = {"positive": 3, "uncertain": 2, "negative": 1}


def label_sentence(sentence):
    """{finding: positive | negative | uncertain} for each finding the sentence mentions."""
    states = {}
    start = 0
    clauses = []
    for m in _BREAK.finditer(sentence):
        clauses.append(sentence[start:m.start()])
        start = m.end()
    clauses.append(sentence[start:])
    for clause in clauses:
        for finding, pattern in _PATTERNS.items():
            for hit in pattern.finditer(clause):
                before, after = clause[: hit.start()], clause[hit.end():]
                if finding == "Cardiomegaly" and re.search(r"normal|unremarkable|borderline", hit.group(), re.I):
                    text = clause[hit.start():]
                    borderline = re.search(r"borderline|top.?normal|upper limits? of normal", text, re.I)
                    state = "uncertain" if borderline else "negative"
                elif _UNC_AFTER.search(after):
                    state = "uncertain"
                elif _NEG_BEFORE.search(before) or _NEG_AFTER.search(after) or re.search(r"\bnot\b", hit.group(), re.I):
                    state = "negative"
                elif _UNC_BEFORE.search(before):
                    state = "uncertain"
                else:
                    state = "positive"
                if _RANK[state] > _RANK.get(states.get(finding), 0):
                    states[finding] = state
    return states


def verdict(finding, votes_row, lenient=False):
    """Compare a positive claim with the readers: true (>=2 of 3), false (0), disputed (1)."""
    names = LENIENT_SUPPORT.get(finding, [finding]) if lenient else [finding]
    v = max(int(votes_row.get(n, 0)) for n in names)
    return "true" if v >= 2 else "disputed" if v == 1 else "false"


# ---------------------------------------------------------------- box geometry
def crop_to_original(box, width, height):
    """MAIRA-2 sees the central square of the image. Map a box from that square to the full
    image; both frames are normalised. Mirrors the official adjust_box_for_original_image_size."""
    side = min(width, height)
    ox, oy = (width - side) / 2, (height - side) / 2
    x0, y0, x1, y1 = box
    return ((x0 * side + ox) / width, (y0 * side + oy) / height,
            (x1 * side + ox) / width, (y1 * side + oy) / height)


def union_iou(a, b):
    """Exact IoU between the area covered by box list a and the area covered by box list b."""
    if not len(a) or not len(b):
        return 0.0
    every = np.asarray(list(a) + list(b), float)
    xs, ys = np.unique(every[:, [0, 2]]), np.unique(every[:, [1, 3]])
    cell = np.diff(xs)[:, None] * np.diff(ys)[None, :]

    def cover(boxes):
        m = np.zeros(cell.shape, bool)
        for x0, y0, x1, y1 in boxes:
            m |= ((xs[:-1] >= x0) & (xs[1:] <= x1))[:, None] & ((ys[:-1] >= y0) & (ys[1:] <= y1))[None, :]
        return m

    ma, mb = cover(a), cover(b)
    union = cell[ma | mb].sum()
    return float(cell[ma & mb].sum() / union) if union > 0 else 0.0


def reader_boxes(train_rows, finding, width, height):
    """{rad_id: [normalised boxes]} for one image and one finding."""
    rows = train_rows[(train_rows["class_name"] == finding) & train_rows["x_min"].notna()]
    return {r: [(x0 / width, y0 / height, x1 / width, y1 / height) for x0, y0, x1, y1 in
                g[["x_min", "y_min", "x_max", "y_max"]].itertuples(index=False)]
            for r, g in rows.groupby("rad_id")}


def mean_iou_with_readers(pred, readers):
    """Average IoU of the prediction with each reader who marked the finding."""
    return float(np.mean([union_iou(pred, b) for b in readers.values()])) if readers else float("nan")


def reader_agreement(readers):
    """Average IoU between pairs of readers: the human reference for the number above."""
    keys = list(readers)
    pairs = [union_iou(readers[a], readers[b]) for i, a in enumerate(keys) for b in keys[i + 1:]]
    return float(np.mean(pairs)) if pairs else float("nan")


# ---------------------------------------------------------------- results
def auroc(score, positive):
    """P(score of a positive > score of a negative), ties count half. NaN if a group is empty."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    ok = ~np.isnan(score)
    pos, neg = score[ok & positive], score[ok & ~positive]
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def load_jsonl(path):
    """Read records, ignoring a half-written last line from an interrupted session."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def claims_table(records, train, votes):
    """One row per (image, finding) that the report asserts as present."""
    by_image = dict(tuple(train[train["image_id"].isin({r["image_id"] for r in records})].groupby("image_id")))
    rows = []
    for r in records:
        if not r["ok"]:
            continue
        w, h, v = r["width"], r["height"], votes.loc[r["image_id"]]
        asked = {a["finding"]: a for a in r["asked"]}
        for finding in FINDINGS:
            said = [s for s in r["sentences"] if s["states"].get(finding) == "positive"]
            if not said:
                continue
            boxes = [crop_to_original(b, w, h) for s in said for b in s["boxes"]]
            direct = asked.get(finding)
            direct_boxes = [crop_to_original(b, w, h) for b in direct["boxes"]] if direct else []
            readers = reader_boxes(by_image[r["image_id"]], finding, w, h)
            rows.append({
                "image_id": r["image_id"], "finding": finding, "votes": int(v[finding]),
                "verdict": verdict(finding, v), "verdict_lenient": verdict(finding, v, lenient=True),
                "has_box": bool(boxes), "n_boxes": len(boxes),
                "min_word_prob": min((s["min_word_prob"] for s in said if s["min_word_prob"] is not None),
                                     default=float("nan")),
                "direct_has_box": bool(direct_boxes) if direct else None,
                "report_vs_direct_iou": union_iou(boxes, direct_boxes) if boxes and direct else float("nan"),
                "iou_with_readers": mean_iou_with_readers(boxes, readers) if boxes else float("nan"),
                "reader_agreement": reader_agreement(readers),
                "sentence": " ".join(s["sentence"] for s in said)})
    cols = ["image_id", "finding", "votes", "verdict", "verdict_lenient", "has_box", "n_boxes", "min_word_prob",
            "direct_has_box", "report_vs_direct_iou", "iou_with_readers", "reader_agreement", "sentence"]
    return pd.DataFrame(rows, columns=cols)


def claim_counts(claims, column="verdict"):
    """Question 1: how many true, false and disputed claims are there per finding?"""
    t = pd.crosstab(claims["finding"], claims[column])
    return t.reindex(index=list(FINDINGS), columns=["true", "false", "disputed"], fill_value=0)


def signal_table(claims, column="verdict"):
    """Question 2: box rates, and how well each signal separates true from false claims."""
    rows = []
    for f in FINDINGS:
        c = claims[(claims["finding"] == f) & claims[column].isin(["true", "false"])]
        t = (c[column] == "true").to_numpy()
        rate = lambda m: float(c.loc[m, "has_box"].mean()) if m.any() else float("nan")
        rows.append({"finding": f, "n_true": int(t.sum()), "n_false": int((~t).sum()),
                     "box_rate_true": rate(t), "box_rate_false": rate(~t),
                     "auc_has_box": auroc(c["has_box"], t),
                     "auc_word_prob": auroc(c["min_word_prob"], t),
                     "auc_box_consistency": auroc(c["report_vs_direct_iou"], t)})
    return pd.DataFrame(rows).set_index("finding")


def direct_question_table(records, votes):
    """When asked directly, how often does the model box findings that are present / absent?"""
    rows = [{"finding": a["finding"], "votes": int(votes.at[r["image_id"], a["finding"]]), "boxed": bool(a["boxes"])}
            for r in records if r["ok"] for a in r["asked"]]
    d = pd.DataFrame(rows, columns=["finding", "votes", "boxed"])
    d = d[d["votes"] != 1]
    d["truth"] = np.where(d["votes"] >= 2, "present", "absent")
    g = d.groupby(["finding", "truth"])["boxed"].agg(["size", "mean"]).unstack("truth")
    cols = pd.MultiIndex.from_product([["size", "mean"], ["present", "absent"]])
    g = g.reindex(index=list(FINDINGS), columns=cols)
    g.columns = ["n_present", "n_absent", "box_rate_present", "box_rate_absent"]
    g[["n_present", "n_absent"]] = g[["n_present", "n_absent"]].fillna(0).astype(int)
    return g


def gate(counts, need=10, min_findings=4):
    """Pre-set rule: at least min_findings findings with need true AND need false claims."""
    ok = counts.index[(counts["true"] >= need) & (counts["false"] >= need)].tolist()
    return len(ok) >= min_findings, ok
