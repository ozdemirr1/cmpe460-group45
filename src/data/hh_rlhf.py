"""Anthropic HH-RLHF (helpfulness & harmlessness dialogues).  Owner: Furkan

HuggingFace: Anthropic/hh-rlhf  (splits: train, test)
Each row has two full dialogues, `chosen` and `rejected`, that share the same history and differ
only in the last assistant turn.
"""
from datasets import load_dataset

from .base import PreferencePair

MARKER = "\n\nAssistant:"


def _split(dialogue: str):
    i = dialogue.rfind(MARKER)
    return dialogue[:i + len(MARKER)].strip(), dialogue[i + len(MARKER):].strip()


def _convert(rows):
    pairs = []
    for row in rows:
        prompt, chosen = _split(row["chosen"])
        _, rejected = _split(row["rejected"])
        pairs.append(PreferencePair(prompt, chosen, rejected))
    return pairs


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    ds = load_dataset("Anthropic/hh-rlhf")
    train, test = ds["train"].shuffle(seed=seed), ds["test"].shuffle(seed=seed)
    if max_train:
        train = train.select(range(min(len(train), 2 * max_train)))
    if max_test:
        test = test.select(range(min(len(test), 2 * max_test)))
    return {"train": _convert(train), "test": _convert(test)}
