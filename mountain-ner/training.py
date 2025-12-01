# training.py
import random
from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
import evaluate

# Base pretrained model to fine-tune for token classification (NER).
MODEL_NAME = "bert-base-cased"

# Path to the dataset in CoNLL-like format: one token and one label per line, sentences separated by an empty line.
DATA_PATH = "mountains_cleaned.txt"


def read_conll(path: str):
    """
    Read a CoNLL-like file where each non-empty line contains:
        TOKEN <whitespace> LABEL
    Sentences are separated by empty lines.
    Returns:
        tokens: List[List[str]]  - tokenized sentences
        labels: List[List[str]]  - corresponding label sequences
    """
    tokens, labels = [], []
    cur_toks, cur_labs = [], []

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()

        # Empty line indicates sentence boundary.
        if not line:
            if cur_toks:
                tokens.append(cur_toks)
                labels.append(cur_labs)
                cur_toks, cur_labs = [], []
            continue

        # Split into token and label (label may not contain spaces).
        tok, lab = line.split(maxsplit=1)
        cur_toks.append(tok)
        cur_labs.append(lab)

    # Add the last sentence if the file does not end with an empty line.
    if cur_toks:
        tokens.append(cur_toks)
        labels.append(cur_labs)

    return tokens, labels


# Load token and label sequences from disk.
tokens, labels = read_conll(DATA_PATH)

# Build label vocabulary and mappings for the model configuration.
label_list = sorted({l for sent in labels for l in sent})
label2id = {l: i for i, l in enumerate(label_list)}
id2label = {i: l for l, i in label2id.items()}

# Create a deterministic train/validation/test split.
idx = list(range(len(tokens)))
random.seed(42)
random.shuffle(idx)

n = len(idx)
n_train = int(n * 0.9)
n_val = int(n * 0.05)

train_idx = idx[:n_train]
val_idx = idx[n_train : n_train + n_val]
test_idx = idx[n_train + n_val :]


def make_ds(idxs):
    """
    Create a Hugging Face Dataset from selected indices.
    Labels are converted from strings to integer IDs.
    """
    return Dataset.from_dict(
        {
            "tokens": [tokens[i] for i in idxs],
            "ner_tags": [[label2id[x] for x in labels[i]] for i in idxs],
        }
    )


# Assemble the split datasets.
ds = DatasetDict(
    {
        "train": make_ds(train_idx),
        "validation": make_ds(val_idx),
        "test": make_ds(test_idx),
    }
)

# Load tokenizer matching the chosen pretrained model.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_and_align(examples):
    """
    Tokenize word-level input and align word-level labels to subword tokens.

    - Special tokens (e.g., [CLS], [SEP]) receive label -100 so they are ignored by the loss.
    - For subword tokens:
        * the first subword receives the word label
        * subsequent subwords receive the same label, except B-* is converted to I-* to preserve BIO consistency
    """
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
    )

    aligned_labels = []

    for i in range(len(examples["tokens"])):
        word_ids = tokenized.word_ids(batch_index=i)
        prev_word_id = None
        label_ids = []

        for word_id in word_ids:
            # Ignore special tokens during training.
            if word_id is None:
                label_ids.append(-100)
                prev_word_id = word_id
                continue

            # Defensive check for malformed examples (should not happen for clean data).
            if word_id >= len(examples["ner_tags"][i]):
                label_ids.append(-100)
                prev_word_id = word_id
                continue

            lab = examples["ner_tags"][i][word_id]

            # Assign the label to the first subword token of the word.
            if word_id != prev_word_id:
                label_ids.append(lab)
            else:
                # For subsequent subwords, convert B-* to I-* to keep BIO tagging correct.
                if id2label[lab].startswith("B-"):
                    label_ids.append(label2id[id2label[lab].replace("B-", "I-")])
                else:
                    label_ids.append(lab)

            prev_word_id = word_id

        aligned_labels.append(label_ids)

    tokenized["labels"] = aligned_labels
    return tokenized


# Tokenize and align labels for all dataset splits.
ds_tok = ds.map(tokenize_and_align, batched=True)

# Initialize the token classification model head on top of the pretrained backbone.
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id,
)

# Use dynamic padding and appropriate label padding for token classification.
data_collator = DataCollatorForTokenClassification(tokenizer)

# SeqEval is the standard NER evaluation metric for BIO-tagged sequences.
metric = evaluate.load("seqeval")


def compute_metrics(p):
    """
    Compute SeqEval metrics.
    Predictions and labels are converted from IDs to label strings.
    Tokens with label -100 are ignored.
    """
    logits, labels_ = p
    preds = logits.argmax(-1)

    true_preds, true_labels = [], []
    for pred, lab in zip(preds, labels_):
        cur_p, cur_l = [], []
        for pi, li in zip(pred, lab):
            if li == -100:
                continue
            cur_p.append(id2label[int(pi)])
            cur_l.append(id2label[int(li)])
        true_preds.append(cur_p)
        true_labels.append(cur_l)

    return metric.compute(predictions=true_preds, references=true_labels)


# Training configuration.
args = TrainingArguments(
    output_dir="mountain-ner-bert",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,  # Effective batch size = 4 * 4 = 16 with reduced memory usage.
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    weight_decay=0.01,
    fp16=False,
    # Logging configuration for monitoring training progress.
    disable_tqdm=False,
    logging_strategy="steps",
    logging_steps=50,
    logging_first_step=True,
    report_to="none",
)

# Trainer encapsulates the training and evaluation loops.
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds_tok["train"],
    eval_dataset=ds_tok["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# Run fine-tuning.
trainer.train()

# Save the final model and tokenizer for inference.
trainer.save_model("mountain-ner-bert")
tokenizer.save_pretrained("mountain-ner-bert")

print("Saved to: mountain-ner-bert")
