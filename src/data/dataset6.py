"""Sixth dataset (to be chosen by Emre, then rename this file and the registry key).  Owner: Emre

TODO (Emre): implement load() like src/data/hh_rlhf.py and src/data/shp.py.
Hint: candidates Intel/orca_dpo_pairs (columns question, chosen, rejected) or a human-vote dataset.
load() must return {"train": [PreferencePair, ...], "test": [PreferencePair, ...]} where every
PreferencePair(prompt, chosen, rejected) is one human preference judgement.
"""
from .base import PreferencePair


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    raise NotImplementedError("dataset6: loader not implemented yet (Emre)")
