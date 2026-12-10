import subprocess
import sys

try:
    import evaluate
except ImportError:
    print("Installing 'evaluate' package...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "evaluate", "datasets", "transformers", "scikit-learn"])
    import evaluate

import argparse
import os
import sqlite3
import numpy as np
import torch
from datasets import ClassLabel, Dataset, DatasetDict, concatenate_datasets, interleave_datasets, load_dataset
import datasets.features.features as _ds_features
from huggingface_hub import login
from sklearn.metrics import classification_report
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

if "List" not in _ds_features._FEATURE_TYPES:
    _ds_features._FEATURE_TYPES["List"] = _ds_features.Sequence

# 1. Unified 6-class taxonomy aligned with MindFlow's adaptation policy
TARGET_LABELS = [
    "anxiety_fear",
    "sadness_grief",
    "anger_frustration",
    "overwhelm_confusion",
    "positive_recovery",
    "neutral",
]

GO_MAP = {
    "fear": "anxiety_fear",
    "nervousness": "anxiety_fear",
    "sadness": "sadness_grief",
    "grief": "sadness_grief",
    "disappointment": "sadness_grief",
    "remorse": "sadness_grief",
    "anger": "anger_frustration",
    "annoyance": "anger_frustration",
    "disgust": "anger_frustration",
    "disapproval": "anger_frustration",
    "confusion": "overwhelm_confusion",
    "embarrassment": "overwhelm_confusion",
    "joy": "positive_recovery",
    "relief": "positive_recovery",
    "optimism": "positive_recovery",
    "gratitude": "positive_recovery",
    "pride": "positive_recovery",
    "caring": "positive_recovery",
    "love": "positive_recovery",
    "excitement": "positive_recovery",
    "admiration": "positive_recovery",
    "amusement": "positive_recovery",
    "neutral": "neutral",
}

# dair-ai/emotion integer IDs: 0=sadness, 1=joy, 2=love, 3=anger, 4=fear, 5=surprise
EMO_MAP = {
    0: "sadness_grief",
    1: "positive_recovery",
    2: "positive_recovery",
    3: "anger_frustration",
    4: "anxiety_fear",
}


def load_collected_db_dataset(db_path: str, min_confidence: float, label_feature: ClassLabel) -> Dataset | None:
    """Loads stored user prompts from SQLite for continual fine-tuning."""
    if not db_path or not os.path.exists(db_path):
        print(f"No local database found at '{db_path}'. Training on base datasets only.")
        return None

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            SELECT DISTINCT sentence, detected_emotion
            FROM analyzed_prompts
            WHERE confidence >= ?
            """,
            (min_confidence,),
        )
        rows = cursor.fetchall()

    valid_records = [
        {"text": sentence, "label": TARGET_LABELS.index(emotion)}
        for sentence, emotion in rows
        if sentence and emotion in TARGET_LABELS
    ]

    if not valid_records:
        print("Database found, but no high-confidence records met threshold yet.")
        return None

    print(f"Loaded {len(valid_records)} high-confidence user sentences from '{db_path}' for retraining.")
    db_ds = Dataset.from_list(valid_records).cast_column("label", label_feature)
    return db_ds


def build_harmonized_dataset(db_path: str = "", min_confidence: float = 0.55) -> DatasetDict:
    """Loads, harmonizes, and interleaves GoEmotions, dair-ai/emotion, and collected SQLite records."""
    label_feature = ClassLabel(names=TARGET_LABELS)
    ds_go = load_dataset("google-research-datasets/go_emotions", "simplified")
    ds_emo = load_dataset("dair-ai/emotion")

    go_names = ds_go["train"].features["labels"].feature.names

    def standardize_go(example):
        for lbl_id in example["labels"]:
            mapped = GO_MAP.get(go_names[lbl_id])
            if mapped is not None:
                return {"text": example["text"], "label": TARGET_LABELS.index(mapped)}
        return {"text": example["text"], "label": -1}

    def standardize_emo(example):
        mapped = EMO_MAP.get(example["label"])
        return {
            "text": example["text"],
            "label": TARGET_LABELS.index(mapped) if mapped else -1,
        }

    merged_splits = {}
    for split in ["train", "validation", "test"]:
        go_clean = (
            ds_go[split]
            .map(standardize_go, remove_columns=ds_go[split].column_names)
            .filter(lambda x: x["label"] != -1)
            .cast_column("label", label_feature)
        )
        emo_clean = (
            ds_emo[split]
            .map(standardize_emo, remove_columns=ds_emo[split].column_names)
            .filter(lambda x: x["label"] != -1)
            .cast_column("label", label_feature)
        )
        merged_splits[split] = interleave_datasets(
            [go_clean, emo_clean],
            probabilities=[0.65, 0.35],
            seed=42,
            stopping_strategy="all_exhausted",
        ).shuffle(seed=42)

    # Merge collected user sentences from SQLite into the training split
    collected_ds = load_collected_db_dataset(db_path, min_confidence, label_feature)
    if collected_ds is not None:
        merged_splits["train"] = concatenate_datasets([merged_splits["train"], collected_ds]).shuffle(seed=42)

    return DatasetDict(merged_splits)


def main():
    parser = argparse.ArgumentParser(description="Train MindFlow Emotion Classifier")
    parser.add_argument("--base_model", type=str, default="distilbert/distilroberta-base")
    parser.add_argument("--output_dir", type=str, default="./mindflow_emotion_model")
    parser.add_argument("--db_path", type=str, default="./mindflow_interactions.db", help="Path to SQLite user logs")
    parser.add_argument("--min_confidence", type=float, default=0.55, help="Minimum confidence for DB pseudo-labels")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--push_to_hub", action="store_true", help="Upload trained model to Hugging Face Hub")
    parser.add_argument(
        "--repo_id",
        type=str,
        default="Loilovich/mindflow-distilroberta-emotion",
        help="Target Hugging Face repository ID",
    )
    # Modified parsing method to ignore interactive IPython kernel parameters
    args, unknown = parser.parse_known_args()

    print(f"Using device: {'CUDA GPU' if torch.cuda.is_available() else 'CPU'}")
    print("Loading and harmonizing datasets...")
    dataset = build_harmonized_dataset(db_path=args.db_path, min_confidence=args.min_confidence)
    print(dataset)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    tokenized_ds = dataset.map(tokenize_batch, batched=True, remove_columns=["text"])

    id2label = {i: lbl for i, lbl in enumerate(TARGET_LABELS)}
    label2id = {lbl: i for i, lbl in enumerate(TARGET_LABELS)}

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(TARGET_LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_metric.compute(predictions=preds, references=labels)["accuracy"]
        macro_f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"]
        return {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}

    training_args = TrainingArguments(
        output_dir="./training_checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_steps=200,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting fine-tuning...")
    trainer.train()

    print("\nEvaluating on held-out test set...")
    test_output = trainer.predict(tokenized_ds["test"])
    y_pred = np.argmax(test_output.predictions, axis=-1)
    y_true = test_output.label_ids
    print(classification_report(y_true, y_pred, target_names=TARGET_LABELS, digits=3))

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model and tokenizer saved locally to: {args.output_dir}")

    if args.push_to_hub:
        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            login(token=hf_token)
        else:
            login()
        model.push_to_hub(args.repo_id)
        tokenizer.push_to_hub(args.repo_id)
        print(f"Successfully uploaded model to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()