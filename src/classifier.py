"""Sentiment Classification using RoBERTa
Trains/Evaluates a 3-class sentiment model (Negative/Neutral/Positive).
Usage:
    python -m src.classifier --raw data/NLP_Kaggle_Dataset.csv --epochs 2
"""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)
import evaluate

def load_splits(csv_path: Path):
    df = pd.read_csv(csv_path)[["review_full", "sentiment_num"]].dropna()
    df["sentiment_num"] = df["sentiment_num"].astype(int)
    return train_test_split(
        df["review_full"], df["sentiment_num"],
        test_size=0.2, random_state=42, stratify=df["sentiment_num"]
    )

def main(raw: Path, model_name: str = "roberta-base", max_len: int = 256, epochs: int = 2, batch: int = 8):
    X_train, X_test, y_train, y_test = load_splits(raw)

    tok = AutoTokenizer.from_pretrained(model_name)

    def tokenize(b):
        return tok(b["text"], padding="max_length", truncation=True, max_length=max_len)

    train_ds = Dataset.from_dict({"text": X_train, "labels": y_train}).map(tokenize, batched=True)
    test_ds  = Dataset.from_dict({"text": X_test,  "labels": y_test}).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

    acc = evaluate.load("accuracy"); f1 = evaluate.load("f1"); prec = evaluate.load("precision"); rec = evaluate.load("recall")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": acc.compute(predictions=preds, references=labels)["accuracy"],
            "precision": prec.compute(predictions=preds, references=labels, average="macro")["precision"],
            "recall": rec.compute(predictions=preds, references=labels, average="macro")["recall"],
            "f1": f1.compute(predictions=preds, references=labels, average="macro")["f1"],
        }

    args = TrainingArguments(
        output_dir=str(Path("outputs")/"classifier"),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds,
                      tokenizer=tok, compute_metrics=compute_metrics)
    trainer.train()
    metrics = trainer.evaluate()
    print("Final metrics:", metrics)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--model", type=str, default="roberta-base")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    main(args.raw, args.model, args.max_len, args.epochs, args.batch)
