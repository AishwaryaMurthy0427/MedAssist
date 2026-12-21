import json
from pathlib import Path

from medassist.nlp import bio, ner_train

TAGS = ["O", "B-Chemical", "B-Disease", "I-Disease", "I-Chemical"]


def test_spans_follow_the_chunk_rule():
    assert bio.spans(["B-Chemical", "O", "B-Disease", "I-Disease", "O"]) == [
        ("Chemical", 0, 1), ("Disease", 2, 4)]  # fmt: skip
    assert bio.spans(["I-Disease", "I-Disease"]) == [("Disease", 0, 2)]
    assert bio.spans(["B-Disease", "I-Chemical"]) == [("Disease", 0, 1), ("Chemical", 1, 2)]
    assert bio.spans(["B-Disease", "B-Disease"]) == [("Disease", 0, 1), ("Disease", 1, 2)]
    assert bio.spans(["O", "O"]) == []


def test_entity_scores_match_a_hand_count():
    gold = [["B-Chemical", "O", "B-Disease", "I-Disease"], ["B-Chemical", "O", "O", "O"]]
    pred = [["B-Chemical", "O", "B-Disease", "O"], ["O", "O", "B-Chemical", "O"]]
    s = bio.entity_scores(gold, pred)
    # chemicals: 1 right, 1 extra, 1 missed; diseases: wrong boundary, so 1 extra and 1 missed
    assert s["Chemical"]["precision"] == 0.5 and s["Chemical"]["recall"] == 0.5
    assert s["Disease"]["f1"] == 0.0
    assert s["overall"]["precision"] == 1 / 3 and s["overall"]["recall"] == 1 / 3
    assert s["overall"]["support"] == 3


def test_words_and_mentions_recover_character_spans():
    text = "Famotidine-associated delirium."
    ws = bio.words(text)
    assert [w for w, _, _ in ws] == ["Famotidine", "-", "associated", "delirium", "."]
    tags = ["B-Chemical", "O", "O", "B-Disease", "O"]
    assert bio.mentions(text, ws, tags) == [
        ("Chemical", "Famotidine", 0, 10), ("Disease", "delirium", 22, 30)]  # fmt: skip


def test_align_labels_first_subword_only_and_back():
    label2id = {t: i for i, t in enumerate(TAGS)}
    id2label = {i: t for t, i in label2id.items()}
    word_ids = [None, 0, 0, 1, 2, 2, None]
    labels = ner_train.align(word_ids, ["B-Chemical", "O", "B-Disease"], label2id)
    assert labels == [-100, 1, -100, 0, 2, -100, -100]
    back = ner_train.first_subword_tags(word_ids, [0, 1, 0, 0, 2, 0, 0], id2label, 4)
    assert back == ["B-Chemical", "O", "B-Disease", "O"]  # the fourth word was cut off


def test_tner_files_if_present_use_the_label_file():
    folder = Path(__file__).resolve().parents[2] / "data" / "kaggle_ner"
    if not (folder / "label.json").exists():
        return
    label2id = json.loads((folder / "label.json").read_text("utf-8"))
    id2label = {i: n for n, i in label2id.items()}
    rows = ner_train.read_split(folder / "valid.json", id2label)
    assert all(len(t) == len(g) for t, g in rows)
