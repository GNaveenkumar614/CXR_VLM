"""Adapter for microsoft/maira-2, using only the processor functions its authors document."""
import numpy as np
import torch

from boxtrust.config import ModelConfig
from boxtrust.geometry import centre_crop_to_full
from boxtrust.models.base import Location, Report, Sentence
from boxtrust.models.maira2_text import parse_grounded, token_char_ends, tokens_in_span


class Maira2:
    def __init__(self, model, processor, config: ModelConfig, revision: str,
                 device="cuda:0", dtype=torch.float16):
        self.model, self.processor, self.config, self.revision = model, processor, config, revision
        self.device, self.dtype = device, dtype

    @classmethod
    def load(cls, config: ModelConfig, token: str) -> "Maira2":
        """Download and load the model, fixing the exact commit so that a run can be repeated."""
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

        revision = config.revision or HfApi().model_info(config.id, token=token).sha
        source = {"trust_remote_code": True, "revision": revision, "token": token}
        precision = ({"quantization_config": BitsAndBytesConfig(load_in_8bit=True)} if config.load_in_8bit
                     else {"torch_dtype": torch.float16})
        model = AutoModelForCausalLM.from_pretrained(config.id, device_map="auto", **source, **precision)
        processor = AutoProcessor.from_pretrained(config.id, **source)
        return cls(model.eval(), processor, config, revision)

    def report(self, image) -> Report:
        """Grounded report for one frontal image, with no invented clinical context."""
        inputs = self.processor.format_and_preprocess_reporting_input(
            current_frontal=image, current_lateral=None, prior_frontal=None, indication=None, technique=None,
            comparison=None, prior_report=None, return_tensors="pt", get_grounding=True)
        ids, probs, truncated = self._generate(inputs, self.config.report_max_new_tokens)
        text, sentences, agrees = self._read(ids, probs, image.size)
        return {"raw_text": text, "sentences": sentences, "truncated": truncated, "parser_agrees": agrees}

    def locate(self, image, phrase: str) -> Location:
        inputs = self.processor.format_and_preprocess_phrase_grounding_input(
            frontal_image=image, phrase=phrase, return_tensors="pt")
        ids, probs, truncated = self._generate(inputs, self.config.locate_max_new_tokens)
        text, sentences, agrees = self._read(ids, probs, image.size)
        return {"raw_text": text, "boxes": [b for s in sentences for b in s["boxes"]],
                "box_probs": [p for s in sentences for p in s["box_probs"]],
                "truncated": truncated, "parser_agrees": agrees}

    def check_box_conversion(self) -> None:
        """Raise if our crop-to-full-image conversion differs from Microsoft's own.

        Microsoft's code rounds to whole pixels and ours does not, so a gap of up to one pixel
        is expected. A real mistake, such as swapped axes or an ignored crop, is far larger.
        """
        box = (0.055, 0.275, 0.445, 0.665)
        for width, height in [(2000, 2600), (2600, 2000), (1500, 1500)]:
            to_pixels = np.array([width, height, width, height])
            ours = np.array(centre_crop_to_full(box, width, height)) * to_pixels
            official = np.array(self.processor.adjust_box_for_original_image_size(box, width, height)) * to_pixels
            if np.abs(ours - official).max() > 1.001:
                raise AssertionError(f"box conversion differs on a {width}x{height} image: "
                                     f"ours {ours}, official {official} (pixels)")

    def _generate(self, inputs, max_new_tokens):
        """Deterministic generation. Returns token ids, their probabilities and a truncation flag."""
        inputs = {k: v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)
                  for k, v in inputs.items() if torch.is_tensor(v)}
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                      return_dict_in_generate=True, output_logits=True)
        ids = out.sequences[0, inputs["input_ids"].shape[-1]:].tolist()
        probs = [float(torch.softmax(step[0].float(), -1)[i])
                 for step, i in zip(out.logits, ids, strict=True)]
        if not np.isfinite(probs).all():
            raise FloatingPointError("non-finite word probabilities (half-precision overflow)")
        end = self.model.generation_config.eos_token_id
        return ids, probs, ids[-1] not in (end if isinstance(end, (list, tuple)) else [end])

    def _decode(self, ids):
        return self.processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def _read(self, ids, probs, size):
        """Raw text, sentences with full-image boxes, and whether the official parser agrees."""
        text = self._decode(ids)
        ends = token_char_ends(self._decode, ids)
        parsed = parse_grounded(text)
        sentences: list[Sentence] = [{
            "sentence": p.sentence,
            "boxes": [centre_crop_to_full(b, *size) for b in p.boxes],
            "word_probs": [probs[k] for k in tokens_in_span(ends, p.text_span)],
            "box_probs": [probs[k] for k in tokens_in_span(ends, p.box_span)]} for p in parsed]
        return text, sentences, self._official_parser_agrees(text, parsed)

    def _official_parser_agrees(self, text, parsed) -> bool | str:
        try:
            official = self.processor.convert_output_to_plaintext_or_grounded_sequence(text.lstrip())
        except Exception as error:  # it rejects truncated text; the reason is kept in the record
            return f"{type(error).__name__}: {error}"[:200]
        if isinstance(official, str):
            return False
        official = [official] if isinstance(official, tuple) else official
        return len(official) == len(parsed) and all(
            len(boxes or []) == len(p.boxes) and np.allclose(np.array(boxes or []), np.array(p.boxes), atol=1e-6)
            for (_, boxes), p in zip(official, parsed, strict=True))
