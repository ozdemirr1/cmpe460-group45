"""Model registry and the reward model wrapper.

All models are decoder-only (causal) language models. A reward model is the pretrained LLM with its
language-modeling head replaced by a linear "score" head that maps the hidden state of the LAST token
of (prompt, response) to one scalar r. It is trained with the Bradley-Terry loss
-log sigmoid(r_chosen - r_rejected) (Ouyang et al., 2022).

Only LoRA adapters (Hu et al., 2021) on the attention / feed-forward projections and the score head
are trained; the LLM weights stay frozen.
"""
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = {
    # Furkan  (Colab Pro, L4 / A100)
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    # Emirhan (free Colab, T4)
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "pythia-410m": "EleutherAI/pythia-410m",
    # Emre    (free Colab, T4)
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "gpt2-medium": "openai-community/gpt2-medium",
}


# LoRA target layers per architecture (attention + feed-forward projections of every decoder block).
# Listing them explicitly keeps the new "score" head out of LoRA: it is trained fully (modules_to_save).
LORA_TARGETS = {
    "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # TinyLlama, SmolLM2
    "gpt_neox": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],                # Pythia
    "gpt2": ["c_attn", "c_proj", "c_fc"],                                                       # GPT-2 (Conv1D)
}


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    if tok.pad_token is None:          # GPT-2, Pythia, TinyLlama have no pad token
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"         # the score is taken from the last non-pad token
    return tok


def _weight_dtype(device: str):
    """Dtype of the FROZEN LLM weights: bfloat16 on Ampere+ GPUs (L4, A100), float16 on older GPUs (T4),
    float32 on CPU. Trainable weights (LoRA, score head) are always kept in float32 (see RewardModel)."""
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


class RewardModel(nn.Module):
    def __init__(self, name: str, pad_token_id: int, device: str, lora_r: int = 16,
                 lora_alpha: int = 32, lora_dropout: float = 0.05, gradient_checkpointing: bool = True):
        super().__init__()
        self.name = name
        backbone = AutoModelForSequenceClassification.from_pretrained(
            MODELS[name], num_labels=1, dtype=_weight_dtype(device))
        backbone.config.pad_token_id = pad_token_id
        if gradient_checkpointing:     # recompute activations in backward: much less GPU memory
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            backbone.config.use_cache = False
        model_type = backbone.config.model_type
        if model_type not in LORA_TARGETS:
            raise KeyError(f"no LoRA target list for model type '{model_type}' (add it to LORA_TARGETS)")
        config = LoraConfig(task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=lora_alpha,
                            lora_dropout=lora_dropout, target_modules=LORA_TARGETS[model_type],
                            modules_to_save=["score"],              # the new reward head is trained fully
                            fan_in_fan_out=(model_type == "gpt2"))  # GPT-2 stores weights transposed (Conv1D)
        self.backbone = get_peft_model(backbone, config)
        # trainable parameters in float32: stable updates and compatible with the fp16 GradScaler
        for p in self.backbone.parameters():
            if p.requires_grad:
                p.data = p.data.float()

    def forward(self, input_ids, attention_mask):
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)

    def trainable_parameters(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total


def build(name: str, device: str, **lora_kwargs):
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}'. Available: {sorted(MODELS)}")
    tok = load_tokenizer(name)
    model = RewardModel(name, tok.pad_token_id, device, **lora_kwargs)
    trainable, total = model.trainable_parameters()
    print(f"{name}: {total / 1e6:.0f}M parameters, {trainable / 1e6:.2f}M trainable (LoRA + score head)")
    return tok, model
