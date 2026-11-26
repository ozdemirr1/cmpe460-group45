"""Orca DPO pairs.  Owner: Emre

HuggingFace: Intel/orca_dpo_pairs (license apache-2.0; only a train split, ~12.9k rows)
About 12k Orca-style examples taken from Open-Orca/OpenOrca. Fields: system, question, chosen, rejected.
prompt = question; the `system` prompt is NOT used (the other datasets have no system prompt, and it
would take part of the prompt token budget).
There is no test split: 10% of the rows are held out with a FIXED split seed (42), independent of
`seed`, so that every model is evaluated on the same test pairs. Training rows whose question also
appears in the test part are dropped (the dataset contains duplicate questions).
Dropped rows: empty question or response, identical responses.
"""
from datasets import load_dataset

from .base import PreferencePair

TEST_SIZE = 0.1
SPLIT_SEED = 42


def _convert(rows, exclude=frozenset()):
    pairs = []
    for row in rows:
        prompt = (row["question"] or "").strip()
        chosen, rejected = (row["chosen"] or "").strip(), (row["rejected"] or "").strip()
        if not (prompt and chosen and rejected) or chosen == rejected or prompt in exclude:
            continue
        pairs.append(PreferencePair(prompt, chosen, rejected))
    return pairs


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    ds = load_dataset("Intel/orca_dpo_pairs")["train"].train_test_split(test_size=TEST_SIZE, seed=SPLIT_SEED)
    train, test = ds["train"].shuffle(seed=seed), ds["test"].shuffle(seed=seed)
    test_prompts = frozenset((q or "").strip() for q in ds["test"]["question"])
    if max_train:
        train = train.select(range(min(len(train), 2 * max_train)))
    if max_test:
        test = test.select(range(min(len(test), 2 * max_test)))
    return {"train": _convert(train, exclude=test_prompts), "test": _convert(test)}
