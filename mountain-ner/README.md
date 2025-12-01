# Mountain NER — BERT Token Classification

## Overview
This repository contains an end-to-end Named Entity Recognition (NER) solution for extracting **mountain and mountain-range names** from English text. The model is fine-tuned from **`bert-base-cased`** using the BIO tagging scheme (`B-MOUNTAIN`, `I-MOUNTAIN`, `O`).

## Task Scope
The project covers:
- Dataset creation (generation/collection + cleaning) in a CoNLL-style format
- Model selection (BERT-based token classification)
- Fine-tuning and evaluation
- Inference demo (script + notebook)

## Deliverables
- Dataset + artifacts used to build it
- Training script (`training.py`)
- Inference script (`test.py`)
- Notebook describing dataset creation (`notebooks/01_dataset_creation.ipynb`)
- Demo notebook (`notebooks/02_demo.ipynb`)
- Trained model weights (`mountain-ner-bert/`) or a link to hosted weights

---

## Data Format
The dataset is stored in a CoNLL-like format:
- Each non-empty line: `TOKEN LABEL`
- Sentences separated by an empty line

Labels:
- `B-MOUNTAIN` — first token of a mountain/mountain-range name  
- `I-MOUNTAIN` — subsequent tokens of the entity  
- `O` — non-entity token  

Example:
```
Mount    B-MOUNTAIN
Everest  I-MOUNTAIN
is       O
...      O
```

---

## Repository Layout
```
.
├── data/
│   ├── mountains_labels.txt         # raw labeled generations (token/label)
│   └── mountains_cleaned.txt        # cleaned dataset used for training
├── notebooks/
│   ├── 01_dataset_creation.ipynb    # dataset creation & cleaning process
│   └── 02_demo.ipynb                # inference demo
├── training.py                       # fine-tuning script
├── test.py                           # inference script (pipeline demo)
├── requirements.txt
└── mountain-ner-bert/                # exported model artifacts (after training)
```

---

## Setup

### Environment
```bash
pip install -r requirements.txt
```

### Dependencies
See `requirements.txt`. Core libraries:
- `transformers`, `datasets`, `evaluate`, `seqeval`, `accelerate`
- `torch` (training/inference)

---

## Model Training

### Run
```bash
python training.py
```

### Output
Training exports model artifacts to:
- `mountain-ner-bert/`

Model weights (zip):
https://drive.google.com/file/d/1Lqrm36wlagQ63XmaNvtMF97ircLXMiEq/view?usp=sharing
---

## Inference

### Run
```bash
python test.py --text "I climbed Mount Everest and hiked in the Alps." --min_score 0.70

```

Inference uses:
- `pipeline("token-classification", aggregation_strategy="simple")`
to merge WordPiece sub-tokens into full entity spans.

---

## Evaluation
Validation metrics are computed with **SeqEval** via the `evaluate` library:
- precision / recall / F1

The dataset is split into:
- train: 90%
- validation: 5%
- test: 5%
with a fixed random seed for reproducibility.

---

## Model Weights
- Local: `./mountain-ner-bert/`
- Optional hosting link: *(add link here if uploaded to HF Hub / Drive)*

---

## Reproducibility
- Random seed is fixed in `training.py`
- Dataset used for training is `data/mountains_cleaned.txt`
- Model base: `bert-base-cased`

---

## Security Note (API keys)
If OpenAI is used for dataset generation, API keys must not be hardcoded or committed.
Use environment variables instead:
```bash
export OPENAI_API_KEY="..."
```

---


