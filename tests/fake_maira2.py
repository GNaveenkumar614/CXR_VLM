"""A scripted stand-in for MAIRA-2, so that the real adapter code can be tested without a GPU.

It checks our code, not MAIRA-2: the processor has the documented method names and signatures,
and the "model" returns fixed text.
"""
import re
import types

import numpy as np
import torch

from boxtrust.models.maira2 import Maira2

EOS = 0


class WordTokenizer:
    """One token per word or tag. Spaces belong to the following word, as in Llama."""

    def __init__(self):
        self.pieces = [""]  # id 0 is the end token and decodes to nothing

    def encode(self, text):
        pieces = re.findall(r"<[^>]*>|\s*[^\s<]+|\s+", text)
        self.pieces += sorted(set(pieces) - set(self.pieces))
        return [self.pieces.index(p) for p in pieces]

    def decode(self, ids, **_):
        return "".join(self.pieces[i] for i in ids)


class FakeProcessor:
    def __init__(self, tokenizer=None):
        self.tokenizer, self.next_text = tokenizer or WordTokenizer(), None

    def _inputs(self, image, text):
        assert image.mode == "RGB"
        self.next_text = text
        return {"input_ids": torch.ones(1, 7, dtype=torch.long), "pixel_values": torch.zeros(1, 3, 4, 4)}

    def format_and_preprocess_reporting_input(self, current_frontal, current_lateral, prior_frontal, indication,
                                              technique, comparison, prior_report, return_tensors, get_grounding):
        assert get_grounding and current_lateral is None and indication is None
        shade = int(np.asarray(current_frontal)[0, 0, 0]) % 3
        lead = ["<obj> There is a small right pleural effusion.<box><x5><y27><x44><y66></box></obj>",
                "<obj> The heart is enlarged.<box><x30><y40><x70><y80></box></obj>",
                "<obj> The lungs are clear.</obj>"][shade]
        return self._inputs(current_frontal, lead + "<obj> No pneumothorax.</obj>")

    def format_and_preprocess_phrase_grounding_input(self, frontal_image, phrase, return_tensors):
        box = "" if phrase.startswith("Atel") else "<box><x10><y20><x40><y60></box>"
        return self._inputs(frontal_image, f"<obj> {phrase}{box}</obj>")

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(ids, **kwargs)

    def convert_output_to_plaintext_or_grounded_sequence(self, text):
        out = []
        for body in re.findall(r"<obj>(.*?)</obj>", text):
            boxes = [tuple(int(v) / 100 + .005 for v in re.findall(r"\d+", b))
                     for b in re.findall(r"<box>(.*?)</box>", body)]
            out.append((body.split("<box>")[0].strip(), boxes or None))
        return out

    def adjust_box_for_original_image_size(self, box, width, height):
        """Rounds down to whole pixels, as Microsoft's version does."""
        side, (x0, y0, x1, y1) = min(width, height), box

        def pixel(value, size):
            return int(value * side + (size - side) / 2) / size

        return pixel(x0, width), pixel(y0, height), pixel(x1, width), pixel(y1, height)


class FakeModel:
    generation_config = types.SimpleNamespace(eos_token_id=EOS)

    def __init__(self, processor):
        self.processor = processor

    def generate(self, input_ids, pixel_values, max_new_tokens, **kwargs):
        assert kwargs["do_sample"] is False and pixel_values.dtype == torch.float32
        full = [*self.processor.tokenizer.encode(self.processor.next_text), EOS]
        ids = full[:max_new_tokens]
        logits = []
        for k, token in enumerate(ids):
            step = torch.zeros(1, 1 + max(full))
            step[0, token] = 3 + k % 5
            logits.append(step)
        return types.SimpleNamespace(sequences=torch.cat([input_ids, torch.tensor([ids])], 1), logits=tuple(logits))


def make_fake_maira2(model_config, processor=None) -> Maira2:
    processor = processor or FakeProcessor()
    return Maira2(FakeModel(processor), processor, model_config, "fake-revision", device="cpu", dtype=torch.float32)
