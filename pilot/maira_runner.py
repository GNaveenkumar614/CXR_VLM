"""Thin wrapper around microsoft/maira-2 using only its documented processor functions,
plus the resumable loop that runs it over the pilot images."""
import json
import time

import numpy as np
import torch

import pilot_utils as pu

MODEL_ID = "microsoft/maira-2"


def load_maira2(token, load_in_8bit=False, revision=None):
    """Load the model and return a Maira2. The exact commit is resolved and recorded."""
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoProcessor
    revision = revision or HfApi().model_info(MODEL_ID, token=token).sha
    kw = dict(trust_remote_code=True, revision=revision, token=token)
    if load_in_8bit:
        from transformers import BitsAndBytesConfig
        extra = dict(quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="auto")
    else:
        extra = dict(torch_dtype=torch.float16, device_map="auto")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kw, **extra).eval()
    return Maira2(model, AutoProcessor.from_pretrained(MODEL_ID, **kw), revision)


class Maira2:
    def __init__(self, model, processor, revision, device="cuda:0", dtype=torch.float16):
        self.model, self.processor, self.revision = model, processor, revision
        self.device, self.dtype = device, dtype

    def _decode(self, ids):
        return self.processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def _generate(self, inputs, max_new_tokens):
        inputs = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                  for k, v in inputs.items() if torch.is_tensor(v)}
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                      return_dict_in_generate=True, output_logits=True)
        ids = out.sequences[0, inputs["input_ids"].shape[-1]:].tolist()
        probs = [float(torch.softmax(step[0].float(), -1)[i]) for step, i in zip(out.logits, ids)]
        if not all(np.isfinite(probs)):
            raise FloatingPointError("non-finite word probabilities (half-precision overflow)")
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else [eos]
        return ids, probs, ids[-1] not in eos

    def _parse(self, ids, probs):
        """Sentences with boxes and word probabilities; also whether the official parser agrees."""
        text = self._decode(ids)
        ends = pu.token_char_ends(self._decode, ids)
        sentences = []
        for s in pu.parse_grounded(text):
            words = [probs[k] for k in pu.tokens_in_span(ends, s["text_span"])]
            boxes = [probs[k] for k in pu.tokens_in_span(ends, s["box_span"])]
            sentences.append({"sentence": s["sentence"], "boxes": s["boxes"], "word_probs": words, "box_probs": boxes,
                              "min_word_prob": min(words, default=None)})
        try:
            official = self.processor.convert_output_to_plaintext_or_grounded_sequence(text.lstrip())
            official = [official] if isinstance(official, tuple) else official
            agrees = not isinstance(official, str) and len(official) == len(sentences) and all(
                np.allclose(np.array(b or []), np.array(s["boxes"]), atol=1e-6) if len(b or []) == len(s["boxes"])
                else False for (_, b), s in zip(official, sentences))
        except Exception as e:  # the official parser rejects truncated text
            agrees = f"{type(e).__name__}: {e}"[:200]
        return text, sentences, agrees

    def report(self, image):
        """Grounded report for one frontal image, with no invented clinical context."""
        inputs = self.processor.format_and_preprocess_reporting_input(
            current_frontal=image, current_lateral=None, prior_frontal=None, indication=None, technique=None,
            comparison=None, prior_report=None, return_tensors="pt", get_grounding=True)
        ids, probs, truncated = self._generate(inputs, 450)
        text, sentences, agrees = self._parse(ids, probs)
        return {"raw_text": text, "sentences": sentences, "truncated": truncated, "parser_agrees": agrees}

    def ask(self, image, phrase):
        """Phrase grounding: boxes for one finding, or none if the model declines."""
        inputs = self.processor.format_and_preprocess_phrase_grounding_input(
            frontal_image=image, phrase=phrase, return_tensors="pt")
        ids, probs, truncated = self._generate(inputs, 150)
        text, sentences, agrees = self._parse(ids, probs)
        return {"raw_text": text, "boxes": [b for s in sentences for b in s["boxes"]],
                "box_probs": [p for s in sentences for p in s["box_probs"]],
                "truncated": truncated, "parser_agrees": agrees}

    def adjust_box(self, box, width, height):
        return tuple(self.processor.adjust_box_for_original_image_size(box, width, height))


def process_image(maira, image_id, path, votes_row, seed):
    """Everything the pilot needs from one image. Findings asked are fixed by (seed, image_id)."""
    t0 = time.time()
    image, meta = pu.render_dicom(path)
    rep = maira.report(image)
    t_report = time.time() - t0
    for s in rep["sentences"]:
        s["states"] = pu.label_sentence(s["sentence"])
    claimed = {f for s in rep["sentences"] for f, st in s["states"].items() if st == "positive"}
    rng = np.random.default_rng([seed, int(image_id[:8], 16)])
    asked = [{"finding": f, "phrase": pu.FINDINGS[f], **maira.ask(image, pu.FINDINGS[f])}
             for f in pu.phrases_to_ask(votes_row, claimed, rng)]
    return {"image_id": image_id, "ok": True, **meta, **rep, "asked": asked,
            "seconds_report": round(t_report, 2), "seconds_total": round(time.time() - t0, 2)}


def run(maira, sample, votes, train_dir, out_path, seed=2026, max_hours=8.0, limit=None, fail_fast=3):
    """Process images not yet in out_path. Failures are recorded, never treated as 'normal'.
    Stops early if the first images all fail, so a broken setup does not use up GPU quota."""
    done = {r["image_id"] for r in pu.load_jsonl(out_path) if r["ok"]}
    todo = [i for i in sample["image_id"][:limit] if i not in done]
    print(f"{len(done)} images already done, {len(todo)} to run")
    start, failures = time.time(), 0
    for n, image_id in enumerate(todo, 1):
        if time.time() - start > max_hours * 3600:
            print(f"Time limit reached after {n - 1} images. Run again to continue.")
            return
        try:
            rec = process_image(maira, image_id, f"{train_dir}/{image_id}.dicom", votes.loc[image_id], seed)
        except Exception as e:
            failures += 1
            rec = {"image_id": image_id, "ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
            print(f"FAILED {image_id}: {rec['error']}")
        rec["model_revision"] = maira.revision
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if failures == n and n >= min(fail_fast, len(todo)):
            raise RuntimeError(f"The first {n} images all failed ({rec['error']}). Fix this before continuing.")
        if n <= 3 or n % 10 == 0:
            per = (time.time() - start) / n
            print(f"{n}/{len(todo)}  {per:.0f}s per image  about {per * (len(todo) - n) / 3600:.1f}h left")
    print(f"Finished. {failures} failures in this session.")
