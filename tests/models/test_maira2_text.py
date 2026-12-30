import pytest

from boxtrust.models.maira2_text import parse_grounded, token_char_ends, tokens_in_span


def test_boxes_and_truncation():
    text = ("<obj> Right effusion.<box><x5><y27><x44><y66></box><box><x0><y0><x9><y9></box></obj>"
            "<obj> No pneumothorax.</obj><obj> Unfinished<box><x1>")
    first, second = parse_grounded(text)  # the unfinished sentence is ignored
    assert (first.sentence, second.sentence) == ("Right effusion.", "No pneumothorax.")
    assert first.boxes[0] == pytest.approx((.055, .275, .445, .665))  # the example on the model card
    assert len(first.boxes) == 2 and second.boxes == [] and second.box_span is None
    assert text[slice(*first.text_span)].strip() == "Right effusion."


def test_tokens_map_to_the_right_characters():
    pieces = ["<obj>", " No", " eff", "usion", ".", "</obj>", ""]
    ends = token_char_ends(lambda ids: "".join(pieces[i] for i in ids), list(range(len(pieces))))
    span = parse_grounded("".join(pieces))[0].text_span
    assert tokens_in_span(ends, span) == [1, 2, 3, 4]
    assert tokens_in_span(ends, None) == []
