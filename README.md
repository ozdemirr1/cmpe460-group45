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
| Emre | `pku_saferlhf`, `orca_dpo_pairs` | `qwen2.5-0.5b` (Qwen2.5-0.5B-Instruct), `gpt2-medium` (GPT-2 Medium) |
| Furkan | `hh_rlhf`, `shp` | `qwen2.5-1.5b` (Qwen2.5-1.5B-Instruct), `smollm2-1.7b` (SmolLM2-1.7B-Instruct) |

Every member trains his 2 models on his 2 datasets (4 runs) and writes his own chapter of the report.

## Code structure
```
run_experiment.py      train + evaluate one (dataset, model) pair -> results/<member>/<dataset>__<model>.json
collect_results.py     group table (one row per run) -> results/group_table.tex
src/data/base.py       PreferencePair, tokenization of (prompt, response), padding
src/data/<dataset>.py  one loader per dataset (registered in src/data/__init__.py):
                       hh_rlhf, shp, ultrafeedback, helpsteer2, pku_saferlhf, orca_dpo_pairs
src/models.py          model registry + RewardModel (decoder-only LLM + LoRA + score head)
src/trainer.py         Bradley–Terry training loop (LoRA), best-epoch selection, evaluation
src/metrics.py         Accuracy / macro-F1 for pairwise preferences
```

## Running on Google Colab (GPU)
```bash
!git clone <repo-url> && cd <repo-folder>
!pip -q install -r requirements.txt
!pip -q uninstall -y torchao        # the preinstalled torchao is incompatible with peft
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
Commit the JSON file in `results/<member>/` after each run.

### Default setup (identical for every run, so the group table is comparable)
| Setting | Value |
|---|---|
| Data | 5,000 training pairs (4,750 train + 250 validation), 2,000 test pairs, `--seed 0` |
| Input | `### Prompt:` + last 160 prompt tokens + `### Response:` + response, max length 384 tokens |
| Model | decoder-only LLM, LoRA r=16 / alpha=32 / dropout 0.05 on attention + feed-forward projections, trainable score head |
| Training | 1 epoch, AdamW lr 1e-4, cosine schedule with warmup, batch 8 x 2 accumulation (effective 16), gradient checkpointing |
| Precision | frozen weights in bfloat16 (L4/A100) or float16 (T4); trainable weights in float32 |

Test sets: the official test split of each dataset, except
- Orca DPO pairs has no official test split: 10% of it is held out with a fixed seed (42), which gives 1,286 test pairs
  (training questions that also appear in the test part are removed);
- HelpSteer2 uses its validation split as test data; after pairing the two responses of each prompt and removing ties
  it gives 371 test pairs;
- UltraFeedback (`test_prefs`) gives 1,985 test pairs after removing empty or identical responses.

### Runtime
| GPU | Speed (1.5B model) | One run |
|---|---|---|
| L4 | about 2.0-2.4 s per step | about 20-25 min |
| T4 | several times slower | about 1 hour or more |

On a T4, smaller models (`qwen2.5-0.5b`, `gpt2-medium`, `pythia-410m`) are fine. If a GPU runs out of memory use
`--batch_size 4 --grad_accum 4` (same effective batch). Add `--wandb` to log to W&B.
Keep the Colab tab open and do not let the computer sleep during a run.

## Results (test split, one run per pair, seed 0)
| Member | Dataset | Model | Test pairs | Accuracy | Macro-F1 |
|---|---|---|---|---|---|
| Emirhan | UltraFeedback | Pythia-410M | 1,985 | 0.543 | 0.543 |
| Emirhan | UltraFeedback | TinyLlama-1.1B | 1,985 | 0.604 | 0.603 |
| Emirhan | HelpSteer2 | Pythia-410M | 371 | 0.569 | 0.568 |
| Emirhan | HelpSteer2 | TinyLlama-1.1B | 371 | 0.625 | 0.624 |
| Emre | PKU-SafeRLHF | GPT-2 Medium | 2,000 | 0.586 | 0.585 |
| Emre | PKU-SafeRLHF | Qwen2.5-0.5B | 2,000 | 0.662 | 0.661 |
| Emre | Orca DPO pairs | GPT-2 Medium | 1,286 | 0.978 | 0.978 |
| Emre | Orca DPO pairs | Qwen2.5-0.5B | 1,286 | 0.993 | 0.993 |
| Furkan | HH-RLHF | Qwen2.5-1.5B | 2,000 | 0.609 | 0.607 |
| Furkan | HH-RLHF | SmolLM2-1.7B | 2,000 | 0.560 | 0.560 |
| Furkan | SHP | Qwen2.5-1.5B | 2,000 | 0.729 | 0.728 |
| Furkan | SHP | SmolLM2-1.7B | 2,000 | 0.704 | 0.703 |

The full result of every run (test metrics, validation metrics, training loss, run time and the exact configuration)
is in `results/<member>/<dataset>__<model>.json`; `python collect_results.py` rebuilds this table and
`results/group_table.tex`. Model weights are not saved.

### Reproducing all twelve runs
```bash
# Emirhan
python run_experiment.py --member emirhan --dataset ultrafeedback --model pythia-410m
python run_experiment.py --member emirhan --dataset ultrafeedback --model tinyllama-1.1b
python run_experiment.py --member emirhan --dataset helpsteer2    --model pythia-410m
python run_experiment.py --member emirhan --dataset helpsteer2    --model tinyllama-1.1b
# Emre
python run_experiment.py --member emre --dataset pku_saferlhf   --model gpt2-medium
python run_experiment.py --member emre --dataset pku_saferlhf   --model qwen2.5-0.5b
python run_experiment.py --member emre --dataset orca_dpo_pairs --model gpt2-medium
python run_experiment.py --member emre --dataset orca_dpo_pairs --model qwen2.5-0.5b
# Furkan
python run_experiment.py --member furkan --dataset hh_rlhf --model qwen2.5-1.5b
python run_experiment.py --member furkan --dataset hh_rlhf --model smollm2-1.7b
python run_experiment.py --member furkan --dataset shp     --model qwen2.5-1.5b
python run_experiment.py --member furkan --dataset shp     --model smollm2-1.7b
```
Datasets and pretrained models are downloaded from the Hugging Face Hub at run time.

## Environment
Experiments were run on Google Colab (December 2026) with NVIDIA L4 (Furkan, Emirhan) and T4 (Emre) GPUs.
Tested package versions: `torch 2.14.1+cu130`, `transformers 5.24.0`, `peft 0.22.0`, `datasets 4.8.5`,
`accelerate 1.16.0`, `scikit-learn 1.6.1`. After `pip install -r requirements.txt`, run
`pip uninstall -y torchao` on Colab (the preinstalled torchao is incompatible with peft).

## Project rules we follow
- No model weights, checkpoints or datasets in the repository / submission zip (see `.gitignore`).
- No notebooks in the submission; experiments are run with `run_experiment.py`.
