"""Dataset registry: name -> loader function.

To add a dataset: create src/data/<name>.py with a `load(max_train, max_test, seed)` function that
returns {"train": [PreferencePair, ...], "test": [PreferencePair, ...]} and register it below.
"""
import random
from typing import Callable, Dict, List

from .base import PreferencePair, clean_pairs
from . import hh_rlhf, shp, ultrafeedback, helpsteer2, pku_saferlhf, orca_dpo_pairs

DATASETS: Dict[str, Callable] = {
    # Furkan
    "hh_rlhf": hh_rlhf.load,
    "shp": shp.load,
    # Emirhan
    "ultrafeedback": ultrafeedback.load,
    "helpsteer2": helpsteer2.load,
    # Emre
    "pku_saferlhf": pku_saferlhf.load,
    "orca_dpo_pairs": orca_dpo_pairs.load,
}


def sample(pairs: List[PreferencePair], n: int, seed: int) -> List[PreferencePair]:
    pairs = clean_pairs(pairs)
    if n and len(pairs) > n:
        pairs = random.Random(seed).sample(pairs, n)
    return pairs


def load_dataset_pairs(name: str, max_train: int, max_test: int, seed: int) -> Dict[str, List[PreferencePair]]:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset '{name}'. Available: {sorted(DATASETS)}")
    splits = DATASETS[name](max_train=max_train, max_test=max_test, seed=seed)
    return {"train": sample(splits["train"], max_train, seed), "test": sample(splits["test"], max_test, seed)}
