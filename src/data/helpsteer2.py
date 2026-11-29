"""Turn HelpSteer2 helpfulness ratings into preference pairs."""

from datasets import load_dataset

from .base import PreferencePair


def _convert(rows):
    responses = {}
    for row in rows:
        prompt = (row["prompt"] or "").strip()
        response = (row["response"] or "").strip()
        if prompt and response:
            responses.setdefault(prompt, []).append((response, row["helpfulness"]))

    pairs = []
    for prompt, rated in responses.items():
        if len(rated) != 2:
            continue
        (first, first_score), (second, second_score) = rated
        if first == second or first_score == second_score:
            continue
        chosen, rejected = (first, second) if first_score > second_score else (second, first)
        pairs.append(PreferencePair(prompt, chosen, rejected))
    return pairs


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    dataset = load_dataset("nvidia/HelpSteer2", "default")
    return {
        "train": _convert(dataset["train"]),
        "test": _convert(dataset["validation"]),
    }
