"""Stanford Human Preferences (SHP): Reddit answers ranked by upvotes.  Owner: Furkan

HuggingFace: stanfordnlp/SHP  (splits: train, validation, test)
Fields: history (question), human_ref_A, human_ref_B, labels (1 = A preferred), score_ratio.
Following the SHP authors, only pairs with score_ratio >= 2 are kept (clear preferences).
"""
from datasets import load_dataset

from .base import PreferencePair

MIN_SCORE_RATIO = 2.0


def _convert(rows):
    pairs = []
    for row in rows:
        if row["score_ratio"] < MIN_SCORE_RATIO:
            continue
        a, b = row["human_ref_A"], row["human_ref_B"]
        chosen, rejected = (a, b) if row["labels"] == 1 else (b, a)
        pairs.append(PreferencePair(row["history"], chosen, rejected))
    return pairs


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    ds = load_dataset("stanfordnlp/SHP")
    train, test = ds["train"].shuffle(seed=seed), ds["test"].shuffle(seed=seed)
    if max_train:
        train = train.select(range(min(len(train), 4 * max_train)))
    if max_test:
        test = test.select(range(min(len(test), 4 * max_test)))
    return {"train": _convert(train), "test": _convert(test)}
