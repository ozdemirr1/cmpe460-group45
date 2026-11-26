# CMPE 460 Final Project – Group 45

**Learning Human Preferences: Comparing Deep Learning Reward Models Across RLHF Preference Datasets**

Emirhan İnan (122202085) · Emre Turgay (122200104) · Furkan Özdemir (123200171)

## Task
A reward model receives a prompt and a response and returns a single score. As in the RLHF stage of
instruction-tuned language models, it is built on a **decoder-only LLM**: the language-modeling head is
replaced by a linear score head on the last token, and the model is fine-tuned with **LoRA** on human
preference pairs (prompt, chosen response, rejected response) using the Bradley–Terry loss
`-log σ(r_chosen − r_rejected)`.
Evaluation: each test pair is shown in a random order (A, B); the model predicts the preferred response
(`r_A > r_B`). We report **Accuracy** and **macro-F1** on the test split of every dataset.

## Who does what
| Member | Datasets | Models |
|---|---|---|
| Emirhan | `ultrafeedback`, `helpsteer2` | `tinyllama-1.1b` (TinyLlama-1.1B-Chat), `pythia-410m` (Pythia-410M) |
| Emre | `pku_saferlhf`, `dataset6` | `qwen2.5-0.5b` (Qwen2.5-0.5B-Instruct), `gpt2-medium` (GPT-2 Medium) |
| Furkan | `hh_rlhf`, `shp` | `qwen2.5-1.5b` (Qwen2.5-1.5B-Instruct), `smollm2-1.7b` (SmolLM2-1.7B-Instruct) |

Every member trains his 2 models on his 2 datasets (4 runs) and writes his own chapter of the report.

## Code structure
```
run_experiment.py      train + evaluate one (dataset, model) pair -> results/<member>/<dataset>__<model>.json
collect_results.py     group table (models x datasets) -> results/group_table.tex
src/data/base.py       PreferencePair, tokenization of (prompt, response), padding
src/data/<dataset>.py  one loader per dataset (registered in src/data/__init__.py)
src/models.py          model registry + RewardModel (decoder-only LLM + LoRA + score head)
src/trainer.py         Bradley–Terry training loop (LoRA), best-epoch selection, evaluation
src/metrics.py         Accuracy / macro-F1 for pairwise preferences
```

## Running on Google Colab (GPU)
```bash
!git clone <repo-url> && cd <repo-folder>
!pip -q install -r requirements.txt
!pip -q uninstall -y torchao        # incompatible with peft on Colab
# 1) quick check (a few minutes)
!python run_experiment.py --member furkan --dataset hh_rlhf --model qwen2.5-1.5b --smoke
# 2) real runs (one per dataset x model)
!python run_experiment.py --member furkan --dataset hh_rlhf --model qwen2.5-1.5b
!python run_experiment.py --member furkan --dataset hh_rlhf --model smollm2-1.7b
!python run_experiment.py --member furkan --dataset shp --model qwen2.5-1.5b
!python run_experiment.py --member furkan --dataset shp --model smollm2-1.7b
# 3) group table
!python collect_results.py
```
Defaults: 5k training pairs, 2k test pairs, 1 epoch, LoRA r=16 / alpha=32 on the attention and feed-forward
projections, lr 1e-4, batch 4 x 4 accumulation, max length 384 (prompt: last 160 tokens), gradient checkpointing on.
The frozen LLM weights are loaded in bfloat16 on L4/A100 and in float16 on T4; trainable weights stay in float32.
If a T4 runs out of memory use `--batch_size 2 --grad_accum 8`. Add `--wandb` to log to W&B.

**Colab note:** the preinstalled `torchao` package is incompatible with `peft`; run `!pip -q uninstall -y torchao`
after installing the requirements.
Commit the JSON files in `results/` after each run.

## Adding your dataset (Emirhan, Emre)
Implement `load()` in your file under `src/data/` (see `hh_rlhf.py` and `shp.py`): it must return
`{"train": [PreferencePair(prompt, chosen, rejected), ...], "test": [...]}`. Test it with `--smoke`.

## Project rules we follow
- No model weights, checkpoints or datasets in the repository / submission zip (see `.gitignore`).
- No notebooks in the submission; experiments are run with `run_experiment.py`.
