from dataclasses import replace

import pytest
from PIL import Image

pytest.importorskip("torch")
from boxtrust.geometry import centre_crop_to_full  # noqa: E402
from fake_maira2 import FakeProcessor, make_fake_maira2  # noqa: E402

TEXT = "<obj> There is cardiomegaly.<box><x5><y27><x44><y66></box></obj><obj> No effusion.</obj>"


@pytest.fixture
def maira2(config):
    return make_fake_maira2(config.model)


def test_boxes_are_returned_in_full_image_coordinates(maira2):
    location = maira2.locate(Image.new("RGB", (64, 80)), "Cardiomegaly.")
    assert location["boxes"] == [pytest.approx(centre_crop_to_full((.105, .205, .405, .605), 64, 80))]
    assert location["parser_agrees"] is True and location["truncated"] is False
    assert maira2.locate(Image.new("RGB", (64, 80)), "Atelectasis.")["boxes"] == []


def test_truncated_report_is_flagged(config):
    short = make_fake_maira2(replace(config.model, report_max_new_tokens=5))
    report = short.report(Image.new("RGB", (64, 80)))
    assert report["truncated"] is True and report["sentences"] == []


def read_with_token_numbers(maira2, ids):
    """Use each token's position as its 'probability', to see which tokens each sentence was given."""
    _, sentences, agrees = maira2._read(ids, list(range(len(ids))), (100, 100))
    assert agrees is True and [s["sentence"] for s in sentences] == ["There is cardiomegaly.", "No effusion."]
    return sentences[0]


def test_probabilities_belong_to_the_right_words(maira2):
    tokenizer = maira2.processor.tokenizer
    ids = tokenizer.encode(TEXT)
    first = read_with_token_numbers(maira2, ids)
    assert tokenizer.decode([ids[k] for k in first["word_probs"]]) == " There is cardiomegaly."
    assert tokenizer.decode([ids[k] for k in first["box_probs"]]) == "<box><x5><y27><x44><y66></box>"


@pytest.mark.network
def test_probabilities_with_a_real_llama_tokenizer(config):
    """Llama splits words into pieces and treats spaces specially, which the simple stand-in does not."""
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained("lmsys/vicuna-7b-v1.5", use_fast=True)
    tokenizer.add_tokens(["<obj>", "</obj>", "<box>", "</box>"] + [f"<{a}{i}>" for a in "xy" for i in range(100)])
    ids = [*tokenizer(TEXT, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id]
    first = read_with_token_numbers(make_fake_maira2(config.model, FakeProcessor(tokenizer)), ids)
    words = tokenizer.convert_ids_to_tokens([ids[k] for k in first["word_probs"]])
    boxes = tokenizer.convert_ids_to_tokens([ids[k] for k in first["box_probs"]])
    assert "".join(words).replace("\u2581", " ").strip() == "There is cardiomegaly."
    assert [b for b in boxes if b.strip("\u2581 ")] == ["<box>", "<x5>", "<y27>", "<x44>", "<y66>", "</box>"]


def test_box_check_accepts_rounding_to_whole_pixels(maira2):
    maira2.check_box_conversion()


@pytest.mark.parametrize("wrong", [
    lambda box, w, h: (box[1], box[0], box[3], box[2]),   # x and y swapped
    lambda box, w, h: box,                                # crop ignored
    lambda box, w, h: tuple(v + 3 / min(w, h) for v in centre_crop_to_full(box, w, h)),  # three pixels off
])
def test_box_check_still_catches_real_mistakes(maira2, monkeypatch, wrong):
    monkeypatch.setattr(maira2.processor, "adjust_box_for_original_image_size", wrong)
    with pytest.raises(AssertionError, match="box conversion differs"):
        maira2.check_box_conversion()
