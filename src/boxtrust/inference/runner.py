"""Run a model over images. Safe to interrupt and run again."""
import time
from pathlib import Path

import numpy as np

from boxtrust import code_version
from boxtrust.claims.rules import POSITIVE, label_sentence
from boxtrust.config import ExperimentConfig
from boxtrust.data.dicom import render_dicom
from boxtrust.findings import FINDINGS, PHRASES
from boxtrust.inference.records import append_record, read_records
from boxtrust.models.base import GroundedModel


def run(model: GroundedModel, image_ids, votes, image_dir, records_path, config: ExperimentConfig, limit=None):
    """Process every image that has no successful record yet, saving after each one.

    A failure is recorded as a failure and never counted as a normal X-ray. If the first few
    images all fail, the run stops, so a broken setup does not use up the GPU quota.
    """
    previous = [r for r in read_records(records_path) if r["ok"]]
    _check_same_conditions(previous, model, config)
    done = {r["image_id"] for r in previous}
    todo = [i for i in list(image_ids)[:limit] if i not in done]
    print(f"{len(done)} images already done, {len(todo)} to run")

    stamp = {"model_revision": model.revision, "settings_id": config.settings_id(), "code_version": code_version()}
    start, failures = time.time(), 0
    for n, image_id in enumerate(todo, 1):
        if time.time() - start >= config.run.max_hours * 3600:
            print(f"Time limit reached after {n - 1} images. Run again to continue.")
            return
        try:
            result = {"ok": True, **process_image(model, image_id, Path(image_dir) / f"{image_id}.dicom",
                                                  votes.loc[image_id], config)}
        except Exception as error:  # one bad image must not end a run of many hours
            failures += 1
            result = {"ok": False, "error": f"{type(error).__name__}: {error}"[:500]}
            print(f"FAILED {image_id}: {result['error']}")
        append_record(records_path, {"image_id": image_id, **result, **stamp})
        if failures == n and n >= min(config.run.stop_after_initial_failures, len(todo)):
            raise RuntimeError(f"The first {n} images all failed ({result['error']}). Fix this before continuing.")
        if n <= 3 or n % 10 == 0:
            per_image = (time.time() - start) / n
            print(f"{n}/{len(todo)}  {per_image:.0f}s per image  "
                  f"about {per_image * (len(todo) - n) / 3600:.1f}h left")
    print(f"Finished. {failures} failures in this session.")


def process_image(model: GroundedModel, image_id: str, path, image_votes, config: ExperimentConfig) -> dict:
    """The model's report and its answers to direct questions for one image."""
    start = time.time()
    image, metadata = render_dicom(path)
    report = model.report(image)
    seconds_report = time.time() - start
    claimed = {finding for s in report["sentences"]
               for finding, label in label_sentence(s["sentence"]).items() if label == POSITIVE}
    # The questions depend only on (seed, image), not on the order in which images are run.
    rng = np.random.default_rng([config.seed, int(image_id[:8], 16)])
    asked = [{"finding": f, "phrase": PHRASES[f], **model.locate(image, PHRASES[f])}
             for f in findings_to_ask(image_votes, claimed, rng, config.questions.n_absent)]
    return {**metadata, **report, "asked": asked,
            "seconds_report": round(seconds_report, 2), "seconds_total": round(time.time() - start, 2)}


def findings_to_ask(image_votes, claimed: set[str], rng, n_absent: int) -> list[str]:
    """Every claimed finding, one that the report missed, and some that no reader marked.

    Uses the labels, so this is for development only. The final test asks about all findings.
    """
    others = [f for f in FINDINGS if f not in claimed]
    missed = [f for f in others if image_votes[f] >= 2]
    absent = [f for f in others if image_votes[f] == 0]
    return ([f for f in FINDINGS if f in claimed]
            + [str(f) for f in rng.permutation(missed)[:1]]
            + [str(f) for f in rng.permutation(absent)[:n_absent]])


def _check_same_conditions(previous, model, config) -> None:
    """Refuse to mix records from different models or settings in one file."""
    revisions = {r["model_revision"] for r in previous} - {model.revision}
    if revisions:
        raise ValueError(f"The records file was made with model revision {sorted(revisions)}, but {model.revision} is "
                         "loaded. Set model.revision in the config to the earlier one, or use a new records file.")
    settings = {r["settings_id"] for r in previous}
    if settings - {config.settings_id(), None}:
        raise ValueError("The records file was made with other settings (seed, model or questions). "
                         "Restore them, or use a new records file.")
    if None in settings:
        print("Note: some records come from the original pilot notebook, which did not save its settings.")
