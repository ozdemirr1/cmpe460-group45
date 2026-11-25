"""UltraFeedback (binarized).  Owner: Emirhan

TODO (Emirhan): implement load() like src/data/hh_rlhf.py and src/data/shp.py.
Hint: HuggingFace HuggingFaceH4/ultrafeedback_binarized, splits train_prefs / test_prefs;
`chosen` and `rejected` are message lists, the last message is the assistant answer.
load() must return {"train": [PreferencePair, ...], "test": [PreferencePair, ...]} where every
PreferencePair(prompt, chosen, rejected) is one human preference judgement.
"""
from .base import PreferencePair


def load(max_train: int = 0, max_test: int = 0, seed: int = 0):
    raise NotImplementedError("ultrafeedback: loader not implemented yet (Emirhan)")
