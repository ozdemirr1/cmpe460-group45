"""Model registry and the reward model wrapper.

A reward model maps (prompt, response) -> one scalar score r. It is trained with the
Bradley-Terry loss  -log sigmoid(r_chosen - r_rejected)  (Ouyang et al., 2022).
"""
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = {
    # Furkan
    "deberta-v3-base": "microsoft/deberta-v3-base",
    "modernbert-base": "answerdotai/ModernBERT-base",
    # Emirhan
    "roberta-base": "FacebookAI/roberta-base",
    "electra-base": "google/electra-base-discriminator",
    # Emre
    "distilroberta": "distilbert/distilroberta-base",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
}


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    if tok.pad_token is None:          # decoder-only models (e.g. Qwen) have no pad token
        tok.pad_token = tok.eos_token
    return tok


class RewardModel(nn.Module):
    def __init__(self, name: str, pad_token_id: int):
        super().__init__()
        self.name = name
        self.backbone = AutoModelForSequenceClassification.from_pretrained(MODELS[name], num_labels=1)
        self.backbone.config.pad_token_id = pad_token_id

    def forward(self, input_ids, attention_mask):
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)


def build(name: str):
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}'. Available: {sorted(MODELS)}")
    tok = load_tokenizer(name)
    return tok, RewardModel(name, tok.pad_token_id)
