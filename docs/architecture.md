# Architecture

## Data flow

```
DICOM + model ──> inference/runner ──> records.jsonl ──> claims/table ──> evaluation ──> tables
                  (GPU, on Kaggle)     (raw outputs)     (no GPU, runs anywhere)
```

| Module | Input → output | May import from |
|---|---|---|
| `findings`, `config`, `geometry` | Shared vocabulary, settings and box arithmetic | nothing in the project |
| `data/` | Label file and DICOM → tables, samples, images | the shared modules |
| `models/` | Image → text and boxes | the shared modules |
| `claims/` | Records and labels → one row per claim | shared modules, `data` |
| `inference/` | Images and a model → records | shared modules, `data`, `models.base`, `claims.rules` |
| `evaluation/` | Claims → statistics | shared modules, `data`, `claims` |

No module imports from one further down the table. `inference` uses `claims.rules` for one purpose: every finding that
the report claims is also asked about directly.

## Decisions

**Records hold raw model output only.** Sentence labels, verdicts and signals are computed when the records are read.
Changing a rule, or replacing the rules with CheXbert, therefore needs no new GPU run.

**Every model returns boxes in full-image coordinates.** MAIRA-2 sees only the central square of an image, and other
models use other conventions. The adapter converts them, so nothing after it depends on the model. A new model is one
new file in `models/` that provides `report`, `locate` and `revision` (see `models/base.py`).

**Settings live in one strict file.** All keys are required, and a misspelt key is an error. There are no hidden
defaults to forget in the paper.

**Every record can be traced.** It carries the model commit, a fingerprint of the settings and a fingerprint of the
code. The runner refuses to add records to a file made with another model version or other settings. A code change alone
does not stop it, so check `code_version` before pooling records for a final result.

**Signals and scoring are kept apart.** In the claims table, columns that use the readers' boxes are marked as scoring
only. They must never be used as a trust signal, because they would not exist in real use.

**The box check allows one pixel.** `Maira2.check_box_conversion` compares our conversion with Microsoft's, which
rounds to whole pixels. The tests confirm that swapped axes, an ignored crop and a three-pixel shift still fail.

**The notebook is thin.** It clones the repository and installs the package, so Kaggle runs the same code that the tests
cover. Code pasted into a notebook would drift away from the tested version.

**Left out on purpose:** a command-line interface, a plugin system, experiment-tracking services and a workflow engine.
One researcher running a few experiments does not need them.

## Not built yet

| Next part | Where it goes | Waiting for |
|---|---|---|
| Usual-position baseline (anatomy control) | `evaluation/` | Finished pilot |
| MedGemma 1.5 and 2 adapters, and the agreed pass mark | `models/medgemma.py`, `evaluation/` | Usual-position baseline |
| Box stability under small image changes | `inference/` | Finished pilot |
| CheXbert labels | `claims/chexbert.py` | Finished pilot |
| Main analysis: AUROC gain, bootstrap intervals, Holm correction | `evaluation/` | Agreed analysis plan |
| Final test config and consensus labels | `configs/`, `data/` | PhysioNet access |
