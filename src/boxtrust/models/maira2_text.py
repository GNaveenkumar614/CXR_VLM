"""Reading MAIRA-2's output text. Needs no GPU and no torch.

Example: <obj> Right effusion.<box><x5><y27><x44><y66></box></obj><obj> No pneumothorax.</obj>
"""
import re
from collections.abc import Callable
from typing import NamedTuple

from boxtrust.geometry import Box

GRID = 100  # coordinates are cell numbers on a 100 x 100 grid

_OBJECT = re.compile(r"<obj>(.*?)</obj>", re.S)
_BOX = re.compile(r"<box>\s*<x(\d+)>\s*<y(\d+)>\s*<x(\d+)>\s*<y(\d+)>\s*</box>")
_TAG = re.compile(r"<[^>]*>")

Span = tuple[int, int]


class ParsedSentence(NamedTuple):
    sentence: str
    boxes: list[Box]        # in the model's own frame: the central square of the image
    text_span: Span         # character positions in the raw text
    box_span: Span | None


def parse_grounded(text: str) -> list[ParsedSentence]:
    """Split a grounded report into sentences. An unfinished last sentence is ignored."""
    parsed = []
    for match in _OBJECT.finditer(text):
        body, start = match.group(1), match.start(1)
        cut = body.find("<box>")
        words = body if cut < 0 else body[:cut]
        parsed.append(ParsedSentence(
            sentence=_TAG.sub("", words).strip(),
            boxes=[tuple((int(v) + 0.5) / GRID for v in cells) for cells in _BOX.findall(body)],
            text_span=(start, start + len(words)),
            box_span=None if cut < 0 else (start + cut, match.end(1))))
    return parsed


def token_char_ends(decode: Callable[[list[int]], str], ids: list[int]) -> list[int]:
    """Character position at which each generated token ends, found by decoding growing prefixes."""
    ends, last = [], 0
    for k in range(1, len(ids) + 1):
        last = max(last, len(decode(ids[:k])))
        ends.append(last)
    return ends


def tokens_in_span(ends: list[int], span: Span | None) -> list[int]:
    """Indices of tokens that contribute at least one character inside span."""
    if span is None:
        return []
    keep, start = [], 0
    for k, end in enumerate(ends):
        if end > start and end > span[0] and start < span[1]:
            keep.append(k)
        start = end
    return keep
