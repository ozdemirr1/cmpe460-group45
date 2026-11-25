"""HelpSteer2.  Owner: Emirhan

TODO (Emirhan): implement load() like src/data/hh_rlhf.py and src/data/shp.py.
Hint: HuggingFace nvidia/HelpSteer2; rows with the same prompt are two responses,
build a pair from the response with the higher `helpfulness` score and drop ties.
load() must return {"train": [PreferencePair, ...], "test": [PreferencePair, ...]} where every
PreferencePair(prompt, chosen, rejected) is one human preference judgement.
"""
from .base import PreferencePair


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    raise NotImplementedError("helpsteer2: loader not implemented yet (Emirhan)")
