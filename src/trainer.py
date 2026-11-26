"""Training / evaluation loops for the reward model (Bradley-Terry loss, LoRA fine-tuning)."""
import copy
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .metrics import preference_metrics


def bradley_terry_loss(r_chosen, r_rejected):
    return -F.logsigmoid(r_chosen - r_rejected).mean()


class RewardTrainer:
    def __init__(self, model, device, lr=2e-5, weight_decay=0.01, epochs=2, warmup=0.1,
                 grad_accum=1, grad_clip=1.0, log_fn=None, log_every=10):
        self.model = model.to(device)
        self.device = device
        self.epochs, self.grad_accum, self.grad_clip = epochs, grad_accum, grad_clip
        self.lr, self.weight_decay, self.warmup = lr, weight_decay, warmup
        self.log_fn = log_fn or (lambda d: None)
        self.log_every = log_every
        # bf16 on Ampere+ GPUs (L4, A100); fp16 + GradScaler on older GPUs (T4); fp32 on CPU
        cuda = device.startswith("cuda")
        self.amp_dtype = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported()
                          else torch.float16 if cuda else None)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)

    def _scores(self, batch):
        c, r = batch["chosen"], batch["rejected"]
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            rc = self.model(c["input_ids"].to(self.device), c["attention_mask"].to(self.device))
            rr = self.model(r["input_ids"].to(self.device), r["attention_mask"].to(self.device))
        return rc.float(), rr.float()

    def _schedule(self, optimizer, total_steps):
        warm = int(self.warmup * total_steps)
        def f(step):
            if step < warm:
                return (step + 1) / max(1, warm)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_steps - warm))))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, f)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, seed: int = 0):
        self.model.eval()
        rcs, rrs, losses = [], [], []
        for batch in loader:
            rc, rr = self._scores(batch)
            losses.append(bradley_terry_loss(rc, rr).item())
            rcs.append(rc.cpu())
            rrs.append(rr.cpu())
        res = preference_metrics(torch.cat(rcs).numpy(), torch.cat(rrs).numpy(), seed=seed)
        res["loss"] = float(sum(losses) / len(losses))
        return res

    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        params = [p for p in self.model.parameters() if p.requires_grad]   # LoRA adapters + score head
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        total = self.epochs * math.ceil(len(train_loader) / self.grad_accum)
        scheduler = self._schedule(optimizer, total)
        best, best_state, history = -1.0, None, []
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            t0, running, n = time.time(), 0.0, 0
            t_fwd = t_opt = 0.0
            for step, batch in enumerate(train_loader, 1):
                ts = time.time()
                rc, rr = self._scores(batch)
                loss = bradley_terry_loss(rc, rr) / self.grad_accum
                self.scaler.scale(loss).backward()
                running += loss.item() * self.grad_accum
                n += 1
                t_fwd += time.time() - ts
                ts = time.time()
                if step % self.grad_accum == 0 or step == len(train_loader):
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                t_opt += time.time() - ts
                if step % self.log_every == 0 or step == len(train_loader):
                    per_step = (time.time() - t0) / step
                    eta = per_step * (len(train_loader) - step) / 60
                    print(f"  step {step}/{len(train_loader)} | {per_step:.2f} s/step "
                          f"(fwd+bwd {t_fwd / step:.2f}, optimizer {t_opt / step:.2f}) | "
                          f"loss {running / n:.4f} | ETA {eta:.1f} min", flush=True)
            tv = time.time()
            val = self.evaluate(val_loader)
            print(f"  validation: {time.time() - tv:.1f} s", flush=True)
            row = {"epoch": epoch, "train_loss": running / max(1, n), "minutes": (time.time() - t0) / 60,
                   **{f"val_{k}": v for k, v in val.items()}}
            history.append(row)
            self.log_fn(row)
            print(f"epoch {epoch} | train loss {row['train_loss']:.4f} | val acc {val['accuracy']:.4f} "
                  f"f1 {val['macro_f1']:.4f} | {row['minutes']:.1f} min", flush=True)
            if val["accuracy"] > best:      # keep the best validation epoch (only trainable weights)
                best = val["accuracy"]
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                              if "lora_" in k or "score" in k}
        if best_state is not None:
            self.model.load_state_dict(best_state, strict=False)
        return history
