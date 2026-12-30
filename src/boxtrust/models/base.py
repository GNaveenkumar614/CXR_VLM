"""The interface that the run loop expects from every model."""
from typing import Protocol, TypedDict

from PIL import Image

from boxtrust.geometry import Box


class Sentence(TypedDict):
    sentence: str
    boxes: list[Box]          # full-image coordinates, whatever the model uses internally
    word_probs: list[float]   # probability of each generated text token
    box_probs: list[float]    # probability of each generated box token


class Report(TypedDict):
    raw_text: str             # exact model output, so parsing can be repeated without a GPU
    sentences: list[Sentence]
    truncated: bool           # True if the length limit was reached
    parser_agrees: bool | str # does the model's official parser give the same result?


class Location(TypedDict):
    raw_text: str
    boxes: list[Box]          # empty if the model declines to draw a box
    box_probs: list[float]
    truncated: bool
    parser_agrees: bool | str


class GroundedModel(Protocol):
    revision: str             # exact model version, saved in every record

    def report(self, image: Image.Image) -> Report:
        """Write a report for one frontal X-ray, with boxes where the model gives them."""

    def locate(self, image: Image.Image, phrase: str) -> Location:
        """Draw boxes for one finding named by the user."""
