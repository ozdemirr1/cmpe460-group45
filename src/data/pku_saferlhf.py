"""PKU-SafeRLHF (safety preferences).  Owner: Emre

TODO (Emre): implement load() like src/data/hh_rlhf.py and src/data/shp.py.
Hint: HuggingFace PKU-Alignment/PKU-SafeRLHF; fields prompt, response_0, response_1,
safer_response_id (use it to decide chosen / rejected).
load() must return {"train": [PreferencePair, ...], "test": [PreferencePair, ...]} where every
PreferencePair(prompt, chosen, rejected) is one human preference judgement.
"""
from .base import PreferencePair


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    raise NotImplementedError("pku_saferlhf: loader not implemented yet (Emre)")
