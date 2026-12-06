"""Train and compare a TF-IDF baseline and a fine-tuned BERT classifier."""

import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline


def load_split(path):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    return ["\n".join(row["events"]) for row in rows], [row["label"] for row in rows]


def metrics(labels, probabilities, threshold):
    predictions = [int(score >= threshold) for score in probabilities]
    return {
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def select_threshold(labels, probabilities):
    candidates = [value / 20 for value in range(1, 20)]
    return max(candidates, key=lambda threshold: (
        f1_score(labels, [int(score >= threshold) for score in probabilities]),
        -abs(threshold - 0.5),
    ))


def fit_baseline(train, args):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=50000),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=args.seed),
    )
    model.fit(*train)
    return lambda texts: model.predict_proba(texts)[:, 1].tolist()


def fit_bert(train, args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, num_labels=2, id2label={0: "Normal", 1: "Anomaly"},
        label2id={"Normal": 0, "Anomaly": 1},
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def encode(texts):
        return tokenizer(
            texts, padding=True, truncation=True, max_length=args.max_length,
            return_tensors="pt",
        ).to(device)

    texts, labels = train
    anomaly_count = sum(labels)
    weights = torch.tensor(
        [len(labels) / (2 * (len(labels) - anomaly_count)), len(labels) / (2 * anomaly_count)],
        dtype=torch.float32, device=device,
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(texts)).tolist()
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            indexes = order[start:start + args.batch_size]
            batch = encode([texts[index] for index in indexes])
            targets = torch.tensor([labels[index] for index in indexes], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(**batch).logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indexes)
        print(f"Epoch {epoch + 1}/{args.epochs} training loss {total_loss / len(texts):.4f}")

    model.save_pretrained(args.out / "model")
    tokenizer.save_pretrained(args.out / "model")

    @torch.inference_mode()
    def probabilities(texts):
        model.eval()
        scores = []
        for start in range(0, len(texts), args.batch_size):
            batch = encode(texts[start:start + args.batch_size])
            scores.extend(model(**batch).logits.softmax(dim=-1)[:, 1].cpu().tolist())
        return scores

    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["baseline", "bert"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", default="google-bert/bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or not 8 <= args.max_length <= 512 or args.learning_rate <= 0:
        parser.error("Use a positive batch size, epoch count and learning rate, and a length of 8–512.")

    train, validation, test = (
        load_split(args.data / f"{name}.jsonl") for name in ("train", "validation", "test")
    )
    args.out.mkdir(parents=True, exist_ok=True)
    fit = fit_baseline if args.model == "baseline" else fit_bert
    probabilities = fit(train, args)
    val_scores = probabilities(validation[0])
    threshold = select_threshold(validation[1], val_scores)
    result = {
        "model": args.model,
        "seed": args.seed,
        "threshold": threshold,
        "validation": metrics(validation[1], val_scores, threshold),
        "test": metrics(test[1], probabilities(test[0]), threshold),
    }
    if args.model == "bert":
        result["training"] = {
            "checkpoint": args.checkpoint, "max_length": args.max_length,
            "batch_size": args.batch_size, "epochs": args.epochs,
            "learning_rate": args.learning_rate,
        }
    report = json.dumps(result, indent=2)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
