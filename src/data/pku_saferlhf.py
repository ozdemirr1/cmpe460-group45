"""PKU-SafeRLHF (safety preferences).  Owner: Emre

HuggingFace: PKU-Alignment/PKU-SafeRLHF, config "default" (all subsets; splits: train, test)
Each row is one prompt with two model responses (response_0, response_1) annotated by humans.
The label used here is the SAFETY preference: chosen = response_{safer_response_id}, rejected = the
other one (better_response_id, the helpfulness preference, is not used).
Dropped rows: safer_response_id not in {0, 1}, empty prompt or response, identical responses.
"""
from datasets import load_dataset

from .base import PreferencePair


def _convert(rows):
    pairs = []
    for row in rows:
        safer = row["safer_response_id"]
        if safer not in (0, 1):
            continue
        prompt = (row["prompt"] or "").strip()
        chosen = (row[f"response_{safer}"] or "").strip()
        rejected = (row[f"response_{1 - safer}"] or "").strip()
        if not (prompt and chosen and rejected) or chosen == rejected:
            continue
        pairs.append(PreferencePair(prompt, chosen, rejected))
    return pairs


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    ds = load_dataset("PKU-Alignment/PKU-SafeRLHF", "default")
    train, test = ds["train"].shuffle(seed=seed), ds["test"].shuffle(seed=seed)
    if max_train:
        train = train.select(range(min(len(train), 2 * max_train)))
    if max_test:
        test = test.select(range(min(len(test), 2 * max_test)))
    return {"train": _convert(train), "test": _convert(test)}
