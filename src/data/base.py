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
    """Encodes a (prompt, response) pair as ONE sequence for a decoder-only reward model:

        [BOS] "### Prompt:\n" <prompt> "\n\n### Response:\n" <response>

    The reward is read from the last token of this sequence. The prompt keeps its LAST
    `max_prompt_tokens` tokens (the end of a conversation is the most relevant part); the response
    is truncated from the right so that the total length is at most `max_length` tokens.
    """

    PROMPT_PREFIX = "### Prompt:\n"
    RESPONSE_PREFIX = "\n\n### Response:\n"

    def __init__(self, tokenizer, max_length: int = 512, max_prompt_tokens: int = 192):
        self.tok = tokenizer
        self.max_length = max_length
        self.max_prompt_tokens = max_prompt_tokens
        # add_special_tokens=True only for the first piece: adds BOS for models that use one (e.g. Llama)
        self.prefix_ids = tokenizer(self.PROMPT_PREFIX, add_special_tokens=True)["input_ids"]
        self.middle_ids = tokenizer(self.RESPONSE_PREFIX, add_special_tokens=False)["input_ids"]

    def __call__(self, prompt: str, response: str) -> Dict[str, List[int]]:
        prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"][-self.max_prompt_tokens:]
        response_ids = self.tok(response, add_special_tokens=False)["input_ids"]
        budget = self.max_length - len(self.prefix_ids) - len(prompt_ids) - len(self.middle_ids)
        ids = self.prefix_ids + prompt_ids + self.middle_ids + response_ids[:max(1, budget)]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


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
