"""Train and evaluate one reward model on one preference dataset.

Example (Colab GPU):
    python run_experiment.py --member furkan --dataset hh_rlhf --model qwen2.5-1.5b
    python run_experiment.py --member furkan --dataset shp --model smollm2-1.7b
Quick check (a few hundred pairs, 1 epoch):
    python run_experiment.py --member furkan --dataset hh_rlhf --model qwen2.5-1.5b --smoke

The result (Accuracy, macro-F1 on the test split + config + training history) is written to
results/<member>/<dataset>__<model>.json. Model weights are NOT saved (project rule).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import load_dataset_pairs
from src.data.base import PairTokenizer, PreferenceCollator, PreferenceDataset
from src.models import build
from src.trainer import RewardTrainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--member", required=True, choices=["emirhan", "emre", "furkan"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--train_samples", type=int, default=10000)
    p.add_argument("--test_samples", type=int, default=2000)
    p.add_argument("--val_fraction", type=float, default=0.05)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--max_prompt_tokens", type=int, default=192)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4, help="LoRA learning rate")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing (faster, more memory)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    p.add_argument("--smoke", action="store_true", help="tiny run to check that everything works")
    args = p.parse_args()
    if args.smoke:
        args.train_samples, args.test_samples, args.epochs = 300, 100, 1

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device} | {args.member} | {args.dataset} | {args.model}", flush=True)

    splits = load_dataset_pairs(args.dataset, args.train_samples, args.test_samples, args.seed)
    n_val = max(1, int(args.val_fraction * len(splits["train"])))
    train_pairs, val_pairs = splits["train"][n_val:], splits["train"][:n_val]
    print(f"pairs: train {len(train_pairs)}, val {len(val_pairs)}, test {len(splits['test'])}", flush=True)

    tokenizer, model = build(args.model, device, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                             gradient_checkpointing=not args.no_grad_ckpt)
    pt = PairTokenizer(tokenizer, args.max_length, args.max_prompt_tokens)
    collate = PreferenceCollator(tokenizer.pad_token_id)
    loaders = {
        "train": DataLoader(PreferenceDataset(train_pairs, pt), batch_size=args.batch_size, shuffle=True, collate_fn=collate),
        "val": DataLoader(PreferenceDataset(val_pairs, pt), batch_size=2 * args.batch_size, collate_fn=collate),
        "test": DataLoader(PreferenceDataset(splits["test"], pt), batch_size=2 * args.batch_size, collate_fn=collate),
    }

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="cmpe460-final-group45", name=f"{args.member}_{args.dataset}_{args.model}",
                         config=vars(args))
    trainer = RewardTrainer(model, device, lr=args.lr, epochs=args.epochs, grad_accum=args.grad_accum,
                            log_fn=(run.log if run else None))
    t0 = time.time()
    history = trainer.fit(loaders["train"], loaders["val"])
    test = trainer.evaluate(loaders["test"], seed=args.seed)
    print(f"TEST | accuracy {test['accuracy']:.4f} | macro-F1 {test['macro_f1']:.4f}", flush=True)

    result = {"member": args.member, "dataset": args.dataset, "model": args.model,
              "test": test, "history": history, "minutes": (time.time() - t0) / 60,
              "n_train": len(train_pairs), "n_test": len(splits["test"]), "config": vars(args)}
    if run:
        run.summary.update({f"test_{k}": v for k, v in test.items()})
        run.finish()
    if not args.smoke:
        out = os.path.join("results", args.member, f"{args.dataset}__{args.model}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
        print("saved", out)


if __name__ == "__main__":
    main()
