"""Local dashboard and API for scoring sessions and reviewing flagged alerts."""

import json
import os
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from html import escape
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field, StringConstraints

from data_pipeline import normalize

RUN = Path(os.environ.get("LOG_ANOMALY_RUN", "runs/hdfs-bert"))
DATABASE = Path(os.environ.get("LOG_ANOMALY_DB", "runs/alerts.db"))


@contextmanager
def database():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


@asynccontextmanager
async def lifespan(app):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    settings = json.loads((RUN / "metrics.json").read_text(encoding="utf-8"))
    app.state.threshold = settings["threshold"]
    app.state.max_length = settings["training"]["max_length"]
    app.state.tokenizer = AutoTokenizer.from_pretrained(RUN / "model", local_files_only=True)
    app.state.model = AutoModelForSequenceClassification.from_pretrained(
        RUN / "model", local_files_only=True
    ).eval()
    app.state.inference = torch.inference_mode
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                score REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
    yield


app = FastAPI(title="BERT Log Anomaly Detection", lifespan=lifespan)

LogLine = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]


class Session(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    lines: list[LogLine] = Field(min_length=1, max_length=512)


@app.post("/score")
def score(session: Session):
    state = app.state
    text = "\n".join(map(normalize, session.lines))
    batch = state.tokenizer(
        text, truncation=True, max_length=state.max_length, return_tensors="pt"
    )
    with state.inference():
        probability = state.model(**batch).logits.softmax(dim=-1)[0, 1].item()
    flagged = probability >= state.threshold
    alert_id = None
    if flagged:
        with database() as db:
            alert_id = db.execute(
                "INSERT INTO alerts (session_id, score) VALUES (?, ?)",
                (session.session_id, probability),
            ).lastrowid
    return {
        "anomaly_score": probability, "threshold": state.threshold,
        "flagged": flagged, "alert_id": alert_id,
    }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    with database() as db:
        alerts = db.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 100").fetchall()
    rows = []
    for alert in alerts:
        alert_id = alert["id"]
        rows.append(f"""
        <tr><td>{escape(alert["session_id"])}</td><td>{alert["score"]:.3f}</td>
        <td>{escape(alert["status"])}</td><td>{escape(alert["created_at"])}</td><td>
        <form method="post">
        <button formaction="/alerts/{alert_id}/confirmed">Confirm</button>
        <button formaction="/alerts/{alert_id}/dismissed">Dismiss</button>
        </form></td></tr>
        """)
    body = "".join(rows) or '<tr><td colspan="5">No alerts yet.</td></tr>'
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Log anomaly alerts</title><style>
    body {{margin: 3rem auto; max-width: 55rem; padding: 0 1rem; font: 1rem system-ui;
      background: #f2f7f8; color: #12333c;}}
    table {{width:100%; border-collapse:collapse; background:white;}}
    th,td {{padding:.8rem; text-align:left; border-bottom:1px solid #dae5e7;}}
    button {{padding:.35rem .6rem; margin:.15rem; cursor:pointer;}}
    </style><h1>Log anomaly alerts</h1><p><a href="/docs">Score a session in the API</a></p>
    <table><thead><tr><th>Session</th><th>Score</th><th>Status</th><th>Time (UTC)</th>
    <th>Review</th></tr></thead><tbody>{body}</tbody></table></html>"""


@app.post("/alerts/{alert_id}/{status}")
def review(alert_id: int, status: Literal["confirmed", "dismissed"]):
    with database() as db:
        updated = db.execute("UPDATE alerts SET status = ? WHERE id = ?", (status, alert_id))
        if updated.rowcount == 0:
            raise HTTPException(status_code=404, detail="Alert not found")
    return RedirectResponse("/", status_code=303)
