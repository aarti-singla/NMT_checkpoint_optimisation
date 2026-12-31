# Diversity- and Trajectory-Aware Checkpoint Optimisation in Neural Machine Translation: An Empirical Study

Authors: Aarti Singla, Manya Pathak, Saurabh Sharma (Thapar Institute of Engineering and Technology, Patiala).

This folder holds the Python source (Kaggle notebooks) behind the paper. All notebooks were run on Kaggle with a single T4 GPU and internet on. Each notebook describes its own settings in its first cell.

## Python source files (start here)

`code/` holds the same work as organised Python files, in the 15 numbered files plus `main.py` structure required by the course
(see `code/README.md` for the table, run commands and notes). Rows 04 to 06 of the course table (knowledge graph) are replaced by
the checkpoint bank, the diversity and trajectory features, and the selection and weighting stage, since this project has no knowledge graph.
Quick test, no GPU: `cd code && pip install -r requirements.txt && python main.py --smoke`.
The notebooks in the folders below are the original Kaggle versions, kept as the record of the actual runs.

## Folder layout

| Folder | Contents | What it is for |
|---|---|---|
| `0_first_prototype_iwslt14/` | `iwslt14_fairseq_pipeline.ipynb`, `iwslt14_pytorch_pipeline.ipynb`, `iwslt14_full_run_60k_updates.ipynb` | First prototype of the checkpoint pool idea on IWSLT14 German to English (fairseq version, then plain PyTorch, then a 60,000 update run). It uses a different data recipe and vocabulary from the paper, so none of the paper's tables come from it. Kept for history. |
| `1_early_pipeline/` | `early_pipeline_core_and_toy_run.ipynb`, `trajectory_diversity_checkpoints_v2.ipynb` | First versions of the pipeline (selector, EMA, soup, schedules). Kept for history. `earlier_versions/` holds three older drafts of the same notebook. |
| `2_german_factorial/` | `checkpoint_diversity_factorial_v6.ipynb` (`earlier_drafts/` holds three older drafts of it) | German to English controlled study: selection by weighting, 8 diversity types, 6 trajectory types, guard on and off, pair and marginal gain analyses. |
| `3_main_runs_german/` | `checkpoint_diversity_FINAL_all_in_one.ipynb`, `nb1_training_runs_followup.ipynb` | The all in one notebook, and its follow up version with extra seeds, cooldown and cosine schedules, low resource runs, extra EMA decays and ensemble BLEU. |
| `4_marathi_tamil_and_french/` | `regional_ALL_runs_v4.ipynb`, `account1_*`, `account2_*` | Marathi and Tamil to English (Samanantar) at several data sizes, plus the French and German cooled branch soup tasks. The two account notebooks split the same task list across two Kaggle accounts. |
| `5_branch_pool/` | `branch_pool_v3.ipynb` | Pool of 4 branches from the same base weights, differing in data order and peak learning rate. |
| `6_analysis_cpu/` | `gold_cpu_analysis.ipynb`, `nb2_seed_level_stats.ipynb` | No GPU needed. Noisy dev stress test and cross seed ensembles from saved probabilities, and seed level statistics (sign test, paired t test, Holm correction). |
| `7_metrics_chrf_comet/` | `nb3_chrfpp_comet_metrics.ipynb` (`earlier_version/` holds the first version) | Rescoring of already decoded outputs with chrF++, TER and COMET (`Unbabel/wmt22-comet-da`), plus a paired bootstrap. |

## Order to run things

1. Training and analysis (GPU): `3_main_runs_german` for German, `4_marathi_tamil_and_french` for Marathi, Tamil and French, `5_branch_pool` for the branch pool. `2_german_factorial` is the controlled German study.
2. Statistics (CPU): attach the outputs of step 1 as Kaggle inputs and run `6_analysis_cpu`.
3. Extra metrics (GPU, internet on): attach the saved `hyps_seed*.json` from step 1 and run `7_metrics_chrf_comet`.

Each training notebook writes per seed results (`results_seed*.csv`), saved translations and a summary zip. Checkpoint banks are written to temporary disk (about 4.4 GB per seed) and are not kept.

## Datasets

All data are public and downloaded by the notebooks themselves, so nothing needs to be uploaded.

| Use | Dataset | How the notebook loads it |
|---|---|---|
| German and French to English training, development and test | IWSLT 2017 | Hugging Face `IWSLT/iwslt2017`, first 200,000 training pairs |
| Out of domain German test | WMT14 de-en news | Hugging Face `wmt14` |
| Marathi and Tamil to English training | Samanantar (AI4Bharat) | Hugging Face, streamed, 50k / 200k / 1M pair subsets |
| Marathi and Tamil development and test | FLORES-200 | Hugging Face `facebook/flores` (the notebooks have a fallback route if it fails) |

Tokenisation: one joint 10,000 token SentencePiece BPE model per run, trained inside the notebook.

## Setup

Python 3 with PyTorch, `sacrebleu`, `sentencepiece`, `datasets`, `pyarrow`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`. The first cell of each notebook installs what it needs. `nb3` installs COMET into a separate folder so it does not clash with the notebook's numpy. Weights & Biases logging is optional and is off unless a `WANDB_API_KEY` secret is set. No keys are stored in these files.

## Main settings (same in every German run)

6+6 Transformer, 36.7M parameters, tied embeddings, 30,000 steps, peak learning rate 5e-4, warm-up 4,000, batch 128, dropout 0.3, label smoothing 0.1, AdamW, 30 saved checkpoints per seed. Guarded selector: lambda 1, mu 0.3, eta 0.3, kappa 0.5, beta 3, K max 8, guard threshold 0.002 on 300 development sentences.
