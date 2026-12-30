import pytest

from boxtrust.data.labels import count_reader_votes, find_competition_dir, load_labels, reader_boxes
from boxtrust.data.sampling import select_pilot
from boxtrust.findings import FINDINGS, NO_FINDING


def test_votes_count_readers_not_boxes(labels):
    assert count_reader_votes(labels).to_numpy().max() == 3


def test_reader_boxes_are_normalised_and_grouped_by_reader(labels):
    first = labels[labels["image_id"] == labels["image_id"].iloc[0]]
    boxes = reader_boxes(first, "Cardiomegaly", 100, 200)
    assert boxes and all(b == [(.1, .1, .5, .3)] * 2 for b in boxes.values())
    assert reader_boxes(first, "Atelectasis", 100, 200) == {}


def test_load_labels_checks_columns_and_class_names(kaggle, tmp_path):
    folder = find_competition_dir(kaggle / "input")
    good = load_labels(folder / "train.csv")
    good.drop(columns="rad_id").to_csv(tmp_path / "a.csv", index=False)
    good[good["class_name"] != "Atelectasis"].to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="rad_id"):
        load_labels(tmp_path / "a.csv")
    with pytest.raises(ValueError, match="Atelectasis"):
        load_labels(tmp_path / "b.csv")


def test_missing_competition_data_gives_instructions(tmp_path):
    with pytest.raises(FileNotFoundError, match="Add Input"):
        find_competition_dir(tmp_path)


def test_selection_is_repeatable_unique_and_enriched(labels):
    votes = count_reader_votes(labels)
    sample = select_pilot(votes, per_finding=10, n_normal=20, seed=2026)
    assert sample.equals(select_pilot(votes, per_finding=10, n_normal=20, seed=2026))
    assert not sample.equals(select_pilot(votes, per_finding=10, n_normal=20, seed=1))
    assert sample["image_id"].is_unique
    for finding in FINDINGS:
        assert (votes.loc[sample["image_id"], finding] >= 2).sum() >= 10
    normal = sample.loc[sample["selected_for"] == NO_FINDING, "image_id"]
    assert len(normal) == 20 and (votes.loc[normal, NO_FINDING] == 3).all()
