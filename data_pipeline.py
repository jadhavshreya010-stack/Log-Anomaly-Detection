"""Build reproducible train, validation and test splits of HDFS block sessions."""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split

BLOCK = re.compile(r"\bblk_-?\d+\b")
ADDRESS = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
NUMBER = re.compile(r"\b\d+\b")


def normalize(line):
    # HDFS_v1 begins each line with date, time and process ID.
    line = re.sub(r"^\d{6}\s+\d{6}\s+\d+\s+", "", line.strip())
    line = ADDRESS.sub(" ADDRESS ", BLOCK.sub(" BLOCK ", line))
    return " ".join(NUMBER.sub(" NUMBER ", line).split())


def read_hdfs(log_path, label_path, sample_size, seed):
    labels = {}
    with label_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            block, label = row["BlockId"].strip(), row["Label"].strip().lower()
            if label not in {"normal", "anomaly"}:
                raise ValueError(f"Unknown label for {block}: {label}")
            value = int(label == "anomaly")
            if block in labels and labels[block] != value:
                raise ValueError(f"Conflicting labels for {block}")
            labels[block] = value
    if sample_size and sample_size < len(labels):
        selected, _ = train_test_split(
            list(labels), train_size=sample_size, random_state=seed,
            stratify=list(labels.values()),
        )
        labels = {block: labels[block] for block in selected}

    sessions = defaultdict(list)
    with log_path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            blocks = set(BLOCK.findall(line)) & labels.keys()
            if blocks:
                event = normalize(line)
                for block in blocks:
                    sessions[block].append(event)
    return [
        {"id": block, "events": events, "label": labels[block]}
        for block, events in sessions.items()
    ]


def demo(seed):
    rng = random.Random(seed)
    sessions = []
    for index in range(120):
        label = int(index % 4 == 0)
        events = ["INFO receiving block", "INFO writing replica"]
        if rng.random() < 0.22:
            events.append("WARN retrying transfer")
        events.append("ERROR checksum mismatch" if label else "INFO transfer complete")
        sessions.append({"id": f"demo-{index}", "events": events, "label": label})
    return sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--sample-size", type=int, default=20000, help="0 uses all labels")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_size < 0 or (args.demo and (args.logs or args.labels)):
        parser.error("Use --demo alone or --logs and --labels with a nonnegative sample size.")
    if not args.demo and not (args.logs and args.labels):
        parser.error("--logs and --labels are required for HDFS.")
    try:
        rows = demo(args.seed) if args.demo else read_hdfs(
            args.logs, args.labels, args.sample_size, args.seed
        )
        train, heldout = train_test_split(
            rows, test_size=0.30, random_state=args.seed,
            stratify=[row["label"] for row in rows],
        )
        validation, test = train_test_split(
            heldout, test_size=0.50, random_state=args.seed,
            stratify=[row["label"] for row in heldout],
        )
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    splits = {"train": train, "validation": validation, "test": test}
    if any(len({row["label"] for row in split}) != 2 for split in splits.values()):
        parser.error("Each split needs both classes. Increase the sample size.")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as output:
            for row in split:
                output.write(json.dumps(row) + "\n")
        print(f"{name}: {len(split)} sessions, {sum(row['label'] for row in split)} anomalous")


if __name__ == "__main__":
    main()
