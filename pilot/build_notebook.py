"""Builds 01_maira2_pilot.ipynb from pilot_utils.py and maira_runner.py, so the notebook
always contains exactly the code that the tests cover. Usage: python build_notebook.py"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text, tag=None):
    cells.append(nbf.v4.new_code_cell(text.strip(), metadata={"tags": [tag]} if tag else {}))


md("""
# MAIRA-2 pilot: can we test whether a box makes a statement more trustworthy?

This pilot answers three questions before the main study:

1. Does MAIRA-2 make enough **true and false** claims per finding to compare them?
2. How often does it draw a box, and does the box carry any information?
3. Does it fit on Kaggle's GPUs, and how long does each image take?

**Before running**
1. Join the [VinBigData competition](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection) and accept its rules.
2. Accept the MAIRA-2 terms on [Hugging Face](https://huggingface.co/microsoft/maira-2) and create a **read** token.
3. In this notebook: *Add Input → Competitions → VinBigData*; *Settings → Accelerator → GPU T4 x2*; *Internet → On*.
4. *Add-ons → Secrets*: add your token with the name `HF_TOKEN`.
5. Keep this notebook **private**: its figures show competition images, which may not be shared.

**These numbers are not results for the paper.** The sample is deliberately rich in abnormal images, and claims are
labelled by simple rules, not CheXbert.
""")

md("## 1. Setup")
code("""
%pip install -q "transformers==4.51.3" accelerate sentencepiece protobuf bitsandbytes "pydicom>=2.4" pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg
""", "install")
code("%%writefile pilot_utils.py\n" + (HERE / "pilot_utils.py").read_text(encoding="utf-8"), "file:pilot_utils.py")
code("%%writefile maira_runner.py\n" + (HERE / "maira_runner.py").read_text(encoding="utf-8"), "file:maira_runner.py")
code("""
import os
os.environ["HF_HOME"] = "/tmp/hf"  # the 27.5 GB of weights do not fit in /kaggle/working

import json, shutil
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import maira_runner as mr
import pilot_utils as pu

SEED = 2026
PER_FINDING = 25      # majority-positive images per finding
N_NORMAL = 65         # images all three readers called normal
MAX_HOURS = 8.0       # stop cleanly before Kaggle ends the session; run again to continue
LOAD_IN_8BIT = False  # set True only if the model does not fit; report it as a different condition

DATA = pu.find_competition_dir("/kaggle/input")
OUT = "/kaggle/working"
RECORDS = f"{OUT}/maira2_records.jsonl"
print("Data:", DATA)
""")

md("""
## 2. Choose the pilot images
The choice is fixed by the seed. `pilot_image_ids.csv` lists the images: **they must never be used in the main test**.
""")
code("""
train = pd.read_csv(f"{DATA}/train.csv")
missing = set(pu.FINDINGS) - set(train["class_name"])
assert not missing, f"class names differ from what we expect: {missing}"
votes = pu.reader_votes(train)
sample = pu.select_pilot(votes, PER_FINDING, N_NORMAL, SEED)
sample.to_csv(f"{OUT}/pilot_image_ids.csv", index=False)

print(f"{len(votes)} labelled images, {len(sample)} in the pilot")
display(pd.DataFrame({"all images (2+ readers)": [(votes[f] >= 2).sum() for f in pu.FINDINGS],
                      "pilot (2+ readers)": [(votes.loc[sample["image_id"], f] >= 2).sum() for f in pu.FINDINGS]},
                     index=list(pu.FINDINGS)))
""")

md("""
**Check by eye:** bones should look white, lungs dark, nothing mirrored, and the green reader boxes should sit on
plausible regions.
""")
code("""
def draw(ax, image, boxes_by_colour, title):
    ax.imshow(image)
    for colour, boxes in boxes_by_colour.items():
        for x0, y0, x1, y1 in boxes:
            ax.add_patch(plt.Rectangle((x0 * image.width, y0 * image.height), (x1 - x0) * image.width,
                                       (y1 - y0) * image.height, fill=False, edgecolor=colour, linewidth=2))
    ax.set_title(title, fontsize=9)
    ax.axis("off")

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, (_, row) in zip(axes, sample[sample["selected_for"] != pu.NO_FINDING].iterrows()):
    image, meta = pu.render_dicom(f"{DATA}/train/{row.image_id}.dicom")
    readers = pu.reader_boxes(train[train["image_id"] == row.image_id], row.selected_for, image.width, image.height)
    draw(ax, image, {"lime": [b for bs in readers.values() for b in bs]},
         f"{row.selected_for}\\n{meta['photometric']}, window stored: {meta['has_window']}")
plt.show()
""")

md("## 3. Load MAIRA-2")
code("""
from kaggle_secrets import UserSecretsClient

print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 2 or LOAD_IN_8BIT, "Choose 'GPU T4 x2', or set LOAD_IN_8BIT = True"
free_gb = shutil.disk_usage("/tmp").free / 1e9
print(f"Free space for weights: {free_gb:.0f} GB")
assert free_gb > 30, "Not enough disk space for the weights"
maira = mr.load_maira2(UserSecretsClient().get_secret("HF_TOKEN"), LOAD_IN_8BIT)
print("MAIRA-2 revision:", maira.revision)
""", "load")

md("""
## 4. Safety checks on three images
This stops the notebook if our box coordinates or our reading of the output differ from Microsoft's own code.
""")
code("""
for w, h in [(2000, 2600), (2600, 2000), (1500, 1500)]:
    box = (0.055, 0.275, 0.445, 0.665)
    assert np.allclose(pu.crop_to_original(box, w, h), maira.adjust_box(box, w, h), atol=1e-6), "box conversion differs"

mr.run(maira, sample, votes, f"{DATA}/train", RECORDS, SEED, MAX_HOURS, limit=3)
first = [r for r in pu.load_jsonl(RECORDS) if r["ok"]][:3]
for r in first:
    print("-" * 80)
    for s in r["sentences"]:
        low = "n/a" if s["min_word_prob"] is None else f"{s['min_word_prob']:.2f}"
        print(f"[{len(s['boxes'])} boxes, lowest word probability {low}] {s['sentence']}  {s['states'] or ''}")
    assert r["sentences"], "no sentences were parsed from the report"
    for part in [r] + r["asked"]:
        assert part["truncated"] or part["parser_agrees"] is True, f"parsers disagree: {part['parser_agrees']}"
print("\\nSafety checks passed.")
""")

md("""
## 5. Run the pilot
Results are saved after every image. If the session stops, run the notebook again **with the saved
`maira2_records.jsonl` in `/kaggle/working`** and it continues where it stopped.
""")
code("""
mr.run(maira, sample, votes, f"{DATA}/train", RECORDS, SEED, MAX_HOURS)
""")

md("## 6. Results")
code("""
records = {r["image_id"]: r for r in pu.load_jsonl(RECORDS)}  # a successful retry replaces an earlier failure
records = list(records.values())
good = [r for r in records if r["ok"]]
claims = pu.claims_table(records, train, votes)
claims.to_csv(f"{OUT}/claims.csv", index=False)
print(f"{len(good)} of {len(sample)} images done, {len(records) - len(good)} failed, "
      f"{sum(r['truncated'] for r in good)} reports cut off at the length limit, "
      f"{sum(r['parser_agrees'] is not True for r in good)} where the two parsers disagree")

print("\\nQUESTION 1: true and false claims per finding")
print("true = 2-3 readers agree, false = 0 readers, disputed = 1 reader")
counts = pu.claim_counts(claims)
display(counts)
print("Same, but an 'opacity' claim also counts as true for consolidation, infiltration, atelectasis or nodule/mass:")
display(pu.claim_counts(claims, "verdict_lenient").loc[["Lung Opacity"]])
passed, usable = pu.gate(counts)
print(f"Findings with at least 10 true and 10 false claims: {usable}")
print("DECISION:", "enough claims, continue to the main study design." if passed else
      "too few claims in too many findings. Change the findings or the sample before continuing.")
""")
code("""
print("QUESTION 2: does the box carry information?")
print("AUC 0.5 = no information, 1.0 = perfect. With few claims these are very uncertain.")
display(pu.signal_table(claims).round(2))

print("When we ask directly about a finding, how often does MAIRA-2 draw a box?")
print("A trustworthy model would draw boxes when the finding is present and decline when it is absent.")
display(pu.direct_question_table(records, votes).round(2))

true_boxed = claims[(claims["verdict"] == "true") & claims["has_box"]]
print("Box overlap (IoU) with the readers for true claims, next to how well the readers agree with each other:")
display(true_boxed.groupby("finding")[["iou_with_readers", "reader_agreement"]].agg(["median", "count"]).round(2))
""")
code("""
print("QUESTION 3: does it fit, and how long does it take?")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: peak {torch.cuda.max_memory_allocated(i) / 1e9:.1f} GB")
sec = pd.Series([r["seconds_total"] for r in good])
print(f"Median {sec.median():.0f}s per image (report alone {np.median([r['seconds_report'] for r in good]):.0f}s)")
print(f"3,000 test images would take about {sec.mean() * 3000 / 3600:.0f} GPU-session hours")
""")

md("""
## 7. Check the claim labels by hand
Open `sentences_to_check.csv`, fill the `correct_label` column where the rule-based label is wrong, and count the
errors. If more than about 1 in 20 is wrong, we fix the rules before trusting the tables above.
""")
code("""
rows = [{"image_id": r["image_id"], "sentence": s["sentence"], "n_boxes": len(s["boxes"]),
         "rule_label": "; ".join(f"{f}: {st}" for f, st in s["states"].items()), "correct_label": ""}
        for r in good for s in r["sentences"]]
unique = pd.DataFrame(rows).drop_duplicates("sentence")
unique.sample(min(200, len(unique)), random_state=SEED).to_csv(f"{OUT}/sentences_to_check.csv", index=False)
boxed_unlabelled = unique[(unique["n_boxes"] > 0) & (unique["rule_label"] == "")]
print(f"{len(unique)} different sentences. {len(boxed_unlabelled)} have a box but match none of our findings, for example:")
display(boxed_unlabelled[["sentence"]].head(15))
""")

md("## 8. Look at examples\nGreen: readers. Red: MAIRA-2's report box. Blue: MAIRA-2's box when asked directly.")
code("""
def show(rows, heading):
    rows = rows.head(4)
    if rows.empty:
        print(heading, "- none")
        return
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5))
    for ax in axes:
        ax.axis("off")
    for ax, c in zip(axes, rows.itertuples()):
        r = next(x for x in good if x["image_id"] == c.image_id)
        image, _ = pu.render_dicom(f"{DATA}/train/{c.image_id}.dicom")
        size = (image.width, image.height)
        report = [pu.crop_to_original(b, *size) for s in r["sentences"] if s["states"].get(c.finding) == "positive"
                  for b in s["boxes"]]
        direct = [pu.crop_to_original(b, *size) for a in r["asked"] if a["finding"] == c.finding for b in a["boxes"]]
        readers = pu.reader_boxes(train[train["image_id"] == c.image_id], c.finding, *size)
        draw(ax, image, {"lime": [b for bs in readers.values() for b in bs], "red": report, "deepskyblue": direct},
             f"{c.finding}: {c.sentence[:70]}")
    fig.suptitle(heading)
    plt.show()

boxed = claims[claims["has_box"]].sample(frac=1, random_state=SEED)
show(boxed[boxed["verdict"] == "true"], "True claims")
show(boxed[boxed["verdict"] == "false"], "False claims (no reader marked this finding)")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i:02d}"
nbf.validate(nb)
nbf.write(nb, HERE / "01_maira2_pilot.ipynb")
print("wrote 01_maira2_pilot.ipynb with", len(cells), "cells")
