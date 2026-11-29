"""Load UltraFeedback's preference pairs."""

from datasets import load_dataset

from .base import PreferencePair


def _convert(rows):
    pairs = []
    for row in rows:
        chosen_messages = row["chosen"]
        rejected_messages = row["rejected"]
        if not chosen_messages or not rejected_messages:
            continue

        prompt = (row["prompt"] or "").strip()
        chosen = (chosen_messages[-1]["content"] or "").strip()
        rejected = (rejected_messages[-1]["content"] or "").strip()
        if not prompt or not chosen or not rejected or chosen == rejected:
            continue

        pairs.append(PreferencePair(prompt, chosen, rejected))
    return pairs


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    dataset = load_dataset("HuggingFaceH4/ultrafeedback_binarized")
    train = dataset["train_prefs"].shuffle(seed=seed)
    test = dataset["test_prefs"].shuffle(seed=seed)

    if max_train:
        train = train.select(range(min(len(train), 2 * max_train)))
    if max_test:
        test = test.select(range(min(len(test), 2 * max_test)))

    return {"train": _convert(train), "test": _convert(test)}
