# BERT Log Anomaly Detection

This project classifies Hadoop Distributed File System (HDFS) block sessions as normal or anomalous. It compares TF-IDF with logistic regression against a fine-tuned BERT model on the same test sessions. A local FastAPI app scores new sessions and records flagged sessions for review.

## Quick start on Windows

In PowerShell, open the project folder and run these commands with Python 3.11 or 3.12 installed.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe data_pipeline.py --demo --out data/demo
.\.venv\Scripts\python.exe train.py baseline --data data/demo --out runs/demo-baseline
```

On macOS or Linux, use `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

The demo generates 120 synthetic sessions. Use it to check installation and data flow. Its metrics are smoke-test output.

## Run on labeled HDFS logs

Download HDFS_v1 from [Loghub](https://github.com/logpai/loghub/tree/master/HDFS), extract it and find `HDFS.log` and `anomaly_label.csv`. The label CSV must have `BlockId` and `Label` columns. Use the actual paths if your extraction layout differs.

The pipeline groups log lines by block ID in file order, masks block IDs, addresses and numbers, and splits by block session using a stratified 70/15/15 split. It samples 20,000 labeled sessions by default and scans the full raw log. Use `--sample-size 0` for the full dataset if you have enough memory. Start with a smaller sample on a laptop. This version uses regex normalization. Drain template extraction is a future addition.

```powershell
.\.venv\Scripts\python.exe data_pipeline.py --logs data/HDFS.log --labels data/anomaly_label.csv --out data/hdfs
.\.venv\Scripts\python.exe train.py baseline --data data/hdfs --out runs/hdfs-baseline
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe train.py bert --data data/hdfs --out runs/hdfs-bert
```

BERT starts from `google-bert/bert-base-uncased` and downloads the checkpoint on first use. The default input is capped at 256 tokens per session. Use `--max-length 512` to retain more context when memory allows. Training uses CUDA when available and runs on CPU otherwise.

Both models pick a decision threshold by validation F1 and apply it to the test set. Compare the two `metrics.json` files for precision, recall, F1, ROC-AUC and confusion matrix. Matrix rows are actual labels, columns are predictions, and the class order is normal then anomaly. Keep the same dataset split for both models.

## Review alerts locally

Once BERT training completes, run the dashboard from the project folder.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app
```

Open [API docs](http://127.0.0.1:8000/docs) to submit a block session with `POST /score`. Provide a session ID and its ordered raw log lines. The app stores flagged sessions by ID and score in SQLite. Use the [dashboard](http://127.0.0.1:8000/) to confirm or dismiss an alert. Reviews update status only. The default server binds to localhost, and the dashboard assumes a single trusted local user.
