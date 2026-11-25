"""Common data structures for preference (reward modeling) datasets.

Every dataset loader returns a dict {"train": [...], "test": [...]} of PreferencePair objects.
A PreferencePair is one human judgement: for the same prompt, `chosen` was preferred over `rejected`.
"""
from dataclasses import dataclass
from typing import Dict, List

import torch
from torch.utils.data import Dataset


@dataclass
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str


def clean_pairs(pairs: List[PreferencePair]) -> List[PreferencePair]:
    """Drops empty or identical responses (they carry no preference signal)."""
    out = []
    for p in pairs:
        c, r = (p.chosen or "").strip(), (p.rejected or "").strip()
        if c and r and c != r:
            out.append(PreferencePair((p.prompt or "").strip(), c, r))
    return out


class PairTokenizer:
    """Encodes (prompt, response) pairs for a reward model.

    The prompt keeps its LAST `max_prompt_tokens` tokens (the end of a conversation is the most
    relevant part); the response is truncated from the right so that the total length <= max_length.
    """

    def __init__(self, tokenizer, max_length: int = 512, max_prompt_tokens: int = 192):
        self.tok = tokenizer
        self.max_length = max_length
        self.max_prompt_tokens = max_prompt_tokens

    def _shorten_prompt(self, prompt: str) -> str:
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) <= self.max_prompt_tokens:
            return prompt
        return self.tok.decode(ids[-self.max_prompt_tokens:])

    def __call__(self, prompt: str, response: str) -> Dict[str, List[int]]:
        enc = self.tok(self._shorten_prompt(prompt), response, truncation="only_second",
                       max_length=self.max_length)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


class PreferenceDataset(Dataset):
    """Tokenizes both responses of every pair once (at construction time)."""

    def __init__(self, pairs: List[PreferencePair], pair_tokenizer: PairTokenizer):
        self.items = [(pair_tokenizer(p.prompt, p.chosen), pair_tokenizer(p.prompt, p.rejected))
                      for p in pairs]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class PreferenceCollator:
    """Pads chosen and rejected sequences of a batch separately (dynamic padding)."""

    def __init__(self, pad_token_id: int):
        self.pad_id = pad_token_id

    def _pad(self, encs):
        n = max(len(e["input_ids"]) for e in encs)
        ids = torch.full((len(encs), n), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(encs), n), dtype=torch.long)
        for i, e in enumerate(encs):
            ids[i, :len(e["input_ids"])] = torch.tensor(e["input_ids"])
            mask[i, :len(e["attention_mask"])] = torch.tensor(e["attention_mask"])
        return {"input_ids": ids, "attention_mask": mask}

    def __call__(self, batch):
        chosen, rejected = zip(*batch)
        return {"chosen": self._pad(chosen), "rejected": self._pad(rejected)}
