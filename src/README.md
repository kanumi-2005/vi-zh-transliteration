# Vietnamese-to-Chinese Transliteration (`src/`)

> **Course Project** - CSC15006 - Nhập môn Xử lý Ngôn ngữ Tự nhiên
> University of Science, Vietnam National University Ho Chi Minh City
> Faculty of Information Technology

## Table of Contents

- [Overview](#overview)
- [Course Information](#course-information)
- [Directory Structure](#directory-structure)
- [Setup](#setup)
- [Configuration](#configuration)
- [Data Processing](#data-processing)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Hyperparameter Tuning](#hyperparameter-tuning)
  - [Candidate Coverage Check](#candidate-coverage-check)
- [Team](#team)
- [License](#license)

## Overview

This directory contains the source code for a bidirectional Vietnamese (Quốc ngữ) and Chinese/Hán-Nôm transliteration system based on a Transformer architecture with lexicon-constrained candidate masking (`CandidateMaskedTransformer`).

The pipeline includes:
- Raw corpus preprocessing and deterministic train/validation/test splitting.
- Hán-Việt dictionary preprocessing, lexicon construction, vocabulary building, and bidirectional candidate-set generation.
- Transformer training with warmup scheduling, label smoothing, mixed precision, early stopping, and TensorBoard logging.
- Test-set evaluation with greedy or beam-search decoding and character-level BLEU (`sacrebleu`).
- Optuna hyperparameter tuning with CSV, JSON, HTML visualization, and Markdown reporting.
- Candidate-set coverage diagnostics on validation and test splits.

## Course Information

| | |
|---|---|
| **Course** | CSC15006 - Nhập môn Xử lý Ngôn ngữ Tự nhiên |
| **Class** | 24_22 |
| **Semester** | 26-27/1 |
| **Topic** | Vietnamese-to-Chinese Transliteration |

## Directory Structure

All commands in this guide are intended to be run from inside `src/`:

```text
src/
├── configs/
│   ├── data_config.py               # Paths, split ratios, tokenizer, vocab, and DataLoader settings
│   ├── model_config.py              # Transformer architecture dimensions and dropout
│   ├── training_config.py           # Optimizer, scheduler, early stopping, device, and checkpoint settings
│   ├── evaluation_config.py         # Checkpoint path, direction, decoding strategy, and BLEU settings
│   └── tuning_config.py             # Optuna sampler, trial count, and hyperparameter search spaces
├── data/
│   ├── corpora_preprocessing.py     # Load aligned corpora and split into train/val/test JSONL
│   ├── dictionary_preprocessing.py  # Convert raw .tab dictionary to JSONL
│   ├── build_leaky_lexicon.py       # Build lexicon from dictionary + train/val/test corpora
│   ├── build_lexicon.py             # Alternative lexicon builder
│   ├── build_vocabulary.py          # Build shared vocabulary from lexicon and train corpus counts
│   ├── build_candidate_set.py       # Build bidirectional token candidate mappings
│   ├── candidate_set.py             # CandidateSet loader and lookup utilities
│   ├── collator.py                  # Batch padding collator
│   ├── corpus.py                    # Corpus and CorpusEntry data structures
│   ├── dataloader.py                # Train/val/test DataLoader builders
│   ├── dataset.py                   # TransliterationDataset
│   ├── dictionary.py                # Dictionary loader/saver
│   ├── lexicon.py                   # Lexicon loader/saver
│   ├── tokenizer.py                 # VietnameseTokenizer and ChineseTokenizer
│   └── vocabulary.py                # Vocabulary management
├── models/
│   ├── encoder.py                   # Transformer encoder
│   ├── decoder.py                   # Transformer decoder
│   ├── positional_encoding.py       # Sinusoidal positional encoding
│   ├── transformer.py               # Base Transformer model
│   └── candidate_masked_transformer.py
│                                    # Transformer wrapper masking logits outside candidate set
├── training/
│   ├── train.py                     # Training entry point
│   ├── trainer.py                   # Training loop, validation, checkpointing, TensorBoard
│   └── loss.py                      # CandidateCrossEntropyLoss
├── evaluation/
│   ├── decoding/
│   │   ├── greedy_search.py         # Greedy decoding
│   │   └── beam_search.py           # Beam-search decoding with length penalty
│   ├── evaluate.py                  # Test-set evaluation entry point
│   └── evaluator.py                 # Evaluator computing loss and sacrebleu BLEU
├── scripts/
│   └── check_candidate_coverage.py  # Candidate-set coverage diagnostics on val/test
├── tuning/
│   ├── tune.py                      # Hyperparameter tuning entry point
│   ├── tuner.py                     # Optuna study runner
│   └── report.py                    # Export trials.csv, best_params.json, HTML plots, and report
├── checkpoints/                     # Saved model checkpoints (best_model.pt, last_checkpoint.pt)
├── runs/                            # TensorBoard logs (runs/transliteration)
├── requirements.txt                 # Minimal Python dependencies
└── README.md                        # Source directory documentation
```

## Setup

Navigate to `src/`, create and activate a virtual environment, and install the minimal dependencies:

```bash
cd src
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Hyperparameters, file paths, and runtime options are defined as Python dataclasses in `src/configs/`:

- [`configs/data_config.py`](configs/data_config.py) (`DataConfig`): resolves `PROJECT_ROOT` to the repository root so `data/` paths work automatically. Configures split ratios (`0.8 / 0.1 / 0.1`, `seed=42`), direction (`"both"`), `batch_size=32`, and tokenizers.
- [`configs/model_config.py`](configs/model_config.py) (`ModelConfig`): `d_model=256`, `encoder_layers=6`, `decoder_layers=6`, `encoder_heads=8`, `decoder_heads=8`, `ffn_dim=1024`, `max_seq_len=256`, `dropout=0.3`.
- [`configs/training_config.py`](configs/training_config.py) (`TrainingConfig`): `epochs=100`, `learning_rate=1e-4`, `weight_decay=1e-5`, `label_smoothing=0.1`, `warmup_steps=1000`, `early_stopping_patience=10`, `mixed_precision="bf16"`, and TensorBoard/checkpoint paths.
- [`configs/evaluation_config.py`](configs/evaluation_config.py) (`EvaluationConfig`): `checkpoint_path="checkpoints/best_model.pt"`, `direction="vi_to_zh"`, `decoding_strategy="beam_search"`, `beam_size=3`, `length_penalty=0.6`, `bleu_tokenize="char"`.
- [`configs/tuning_config.py`](configs/tuning_config.py) (`TuningConfig`): `n_trials=50`, `sampler="tpe"`, `output_dir="experiments/tuning/transformer_vi_to_zh"`, and search spaces for learning rate, weight decay, label smoothing, and warmup steps.

Except for `--resume` in `training.train`, scripts read their settings directly from these config dataclasses rather than CLI flags.

## Data Processing

Run the following commands in order from inside `src/`:

1. **Preprocess and split raw corpora** into `data/processed/corpora/{train,val,test}.jsonl`:

   ```bash
   python -m data.corpora_preprocessing
   ```

   Reads aligned `<book>.no.txt` and `<book>.vi.txt` files from `data/raw/corpora/<book>/`.

2. **Preprocess the raw Hán-Việt dictionary** into `data/processed/dictionaries/dictionary.jsonl`:

   ```bash
   python -m data.dictionary_preprocessing
   ```

   Reads `data/raw/dictionaries/Tu-dien-ThienChuu-TranVanChanh.tab`.

3. **Build the lexicon** (`data/processed/lexicon/lexicon.jsonl`):

   ```bash
   python -m data.build_leaky_lexicon
   ```

   Combines entries from the processed dictionary with aligned pairs from `train.jsonl`, `val.jsonl`, and `test.jsonl`. *(Note: as the module name indicates, this script includes `val` and `test` splits when constructing the lexicon.)*

4. **Build the shared vocabulary** (`data/processed/vocab/vocab.json`):

   ```bash
   python -m data.build_vocabulary
   ```

   Builds token mappings from `lexicon.jsonl` and records token frequencies from `train.jsonl`.

5. **Build the bidirectional candidate set** (`data/processed/candidate_set.json`):

   ```bash
   python -m data.build_candidate_set
   ```

   Creates token-to-token candidate mappings (`Hán tự <-> Hán-Việt`) used by `CandidateMaskedTransformer`.

## Usage

Run all commands from inside `src/`.

### Training

Train `CandidateMaskedTransformer` from scratch:

```bash
python -m training.train
```

Resume training from `checkpoints/last_checkpoint.pt`:

```bash
python -m training.train --resume
```

Outputs:
- Checkpoints: `checkpoints/best_model.pt` and `checkpoints/last_checkpoint.pt`
- TensorBoard logs: `runs/transliteration/` (view with `tensorboard --logdir runs/transliteration`)

### Evaluation

Evaluate a trained checkpoint on `data/processed/corpora/test.jsonl`:

```bash
python -m evaluation.evaluate
```

Uses `EvaluationConfig` (default: `checkpoints/best_model.pt`, `direction="vi_to_zh"`, `decoding_strategy="beam_search"`, `beam_size=3`) and prints Test Loss and `sacrebleu` BLEU score.

### Hyperparameter Tuning

Run Optuna hyperparameter tuning using `src/tuning/tune.py` (note: the module is `tuning.tune`, not `tuning.py`):

```bash
python -m tuning.tune
```

Tuning outputs (`trials.csv`, `best_params.json`, Optuna HTML plots, and a Markdown summary) are saved to `TuningConfig.output_dir` (default: `experiments/tuning/transformer_vi_to_zh`).

### Candidate Coverage Check

Check how well `data/processed/candidate_set.json` covers token pairs in `val.jsonl` and `test.jsonl` for both `vi_to_zh` and `zh_to_vi`:

```bash
python -m scripts.check_candidate_coverage
```

Prints coverage statistics and the top 30 uncovered pairs per split/direction, and saves the full uncovered-pairs JSON report to `data/reports/candidate_coverage.txt`.

## Team

| Name | Student ID | Role |
|---|---|---|
| Hoàng Ngọc Phú | 23120010 | Team Lead |
| Hoàng Ngọc Quí | 23120077 | Member |
| Nguyễn Duy Bảo | 23120113 | Member |

## License

This project is developed for educational purposes as part of the Introduction to Natural Language Processing course (`CSC15006`) at VNUHCM-US.
