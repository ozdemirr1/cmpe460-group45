# CMPE 460 Final Project – Group 45

**Learning Human Preferences: Comparing Deep Learning Reward Models Across RLHF Preference Datasets**

Emirhan İnan (122202085) · Emre Turgay (122200104) · Furkan Özdemir (123200171)

## Task
A reward model receives a prompt and a response and returns a single score. It is trained on human
preference pairs (prompt, chosen response, rejected response) with the Bradley–Terry loss
`-log σ(r_chosen − r_rejected)`, as in the RLHF stage of instruction-tuned language models.
Evaluation: each test pair is shown in a random order (A, B); the model predicts the preferred response
(`r_A > r_B`). We report **Accuracy** and **macro-F1** on the test split of every dataset.

## Who does what
| Member | Datasets | Models |
|---|---|---|
| Emirhan | `ultrafeedback`, `helpsteer2` | `roberta-base`, `electra-base` |
| Emre | `pku_saferlhf`, `dataset6` | `distilroberta`, `qwen2.5-0.5b` |
| Furkan | `hh_rlhf`, `shp` | `deberta-v3-base`, `modernbert-base` |

Every member trains his 2 models on his 2 datasets (4 runs) and writes his own chapter of the report.

## Code structure
```
run_experiment.py      train + evaluate one (dataset, model) pair -> results/<member>/<dataset>__<model>.json
collect_results.py     group table (models x datasets) -> results/group_table.tex
src/data/base.py       PreferencePair, tokenization of (prompt, response), padding
src/data/<dataset>.py  one loader per dataset (registered in src/data/__init__.py)
src/models.py          model registry + RewardModel (pretrained encoder + 1 output score)
src/trainer.py         Bradley–Terry training loop, best-epoch selection, evaluation
src/metrics.py         Accuracy / macro-F1 for pairwise preferences
```

## Running on Google Colab (GPU)
```bash
!git clone <repo-url> && cd <repo-folder>
!pip -q install -r requirements.txt
# 1) quick check (a few minutes)
!python run_experiment.py --member furkan --dataset hh_rlhf --model deberta-v3-base --smoke
# 2) real runs (one per dataset x model)
!python run_experiment.py --member furkan --dataset hh_rlhf --model deberta-v3-base
!python run_experiment.py --member furkan --dataset hh_rlhf --model modernbert-base
!python run_experiment.py --member furkan --dataset shp --model deberta-v3-base
!python run_experiment.py --member furkan --dataset shp --model modernbert-base
# 3) group table
!python collect_results.py
```
Defaults: 20k training pairs, 2k test pairs, 2 epochs, lr 2e-5, batch 8 x 2 accumulation, max length 512.
On a T4 (16 GB) use `--batch_size 4 --grad_accum 4` if memory is not enough. Add `--wandb` to log to W&B.
Commit the JSON files in `results/` after each run.

## Adding your dataset (Emirhan, Emre)
Implement `load()` in your file under `src/data/` (see `hh_rlhf.py` and `shp.py`): it must return
`{"train": [PreferencePair(prompt, chosen, rejected), ...], "test": [...]}`. Test it with `--smoke`.

## Project rules we follow
- No model weights, checkpoints or datasets in the repository / submission zip (see `.gitignore`).
- No notebooks in the submission; experiments are run with `run_experiment.py`.
