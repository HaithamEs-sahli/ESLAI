from __future__ import annotations

from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
import threading
import uuid

import yfinance as yf
from flask import Flask, jsonify, render_template, request

from main import load_config
from trainer import train_and_evaluate

app = Flask(__name__)
RUNS: dict[str, dict[str, Any]] = {}
RUNS_LOCK = threading.Lock()


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _run_training_job(job_id: str, run_cfg: dict, episodes: int) -> None:
    with RUNS_LOCK:
        RUNS[job_id]["state"] = "analyzing"
        RUNS[job_id]["started_at"] = _now_str()
        RUNS[job_id]["status_text"] = "Analyzing: training in progress"

    def job_logger(message: str) -> None:
        with RUNS_LOCK:
            RUNS[job_id]["logs"].append(message)

    def job_progress(update: dict) -> None:
        with RUNS_LOCK:
            ep = int(update["episode"])
            total = int(update["total_episodes"])
            pct = int((ep / max(total, 1)) * 100)
            RUNS[job_id]["progress"] = pct
            RUNS[job_id]["episode"] = ep
            RUNS[job_id]["total_episodes"] = total
            RUNS[job_id]["status_text"] = f"Analyzing: episode {ep}/{total}"

    try:
        start_run = perf_counter()
        result = train_and_evaluate(
            run_cfg,
            episodes=episodes,
            logger=job_logger,
            progress_callback=job_progress,
        )
        result["run_seconds"] = round(perf_counter() - start_run, 2)
        result["completed_at"] = _now_str()
        with RUNS_LOCK:
            RUNS[job_id]["result"] = result
            RUNS[job_id]["state"] = "done"
            RUNS[job_id]["progress"] = 100
            RUNS[job_id]["status_text"] = "Done: run completed successfully"
            RUNS[job_id]["completed_at"] = result["completed_at"]
    except Exception as exc:
        with RUNS_LOCK:
            RUNS[job_id]["error"] = str(exc)
            RUNS[job_id]["state"] = "error"
            RUNS[job_id]["status_text"] = "Error: run failed"
            RUNS[job_id]["completed_at"] = _now_str()


def _create_training_job(run_cfg: dict, episodes: int) -> str:
    job_id = str(uuid.uuid4())
    with RUNS_LOCK:
        RUNS[job_id] = {
            "id": job_id,
            "state": "queued",
            "status_text": "Queued: waiting to start",
            "progress": 0,
            "episode": 0,
            "total_episodes": episodes,
            "logs": [],
            "result": None,
            "error": None,
            "started_at": None,
            "completed_at": None,
        }

    thread = threading.Thread(
        target=_run_training_job,
        args=(job_id, run_cfg, episodes),
        daemon=True,
    )
    thread.start()
    return job_id


@app.route("/", methods=["GET", "POST"])
def index():
    cfg = load_config(Path("configs/default.yaml"))
    form_data = {
        "ticker": str(cfg.get("ticker", "AAPL")),
        "start_date": str(cfg.get("start_date", "2018-01-01")),
        "end_date": str(cfg.get("end_date", "2025-01-01")),
        "interval": str(cfg.get("interval", "1d")),
        "episodes": 10,
        "paper_only": False,
    }
    bootstrap_job_id = None

    if request.method == "POST":
        form_data["ticker"] = str(request.form.get("ticker", form_data["ticker"])).strip().upper()
        form_data["start_date"] = str(request.form.get("start_date", form_data["start_date"])).strip()
        form_data["end_date"] = str(request.form.get("end_date", form_data["end_date"])).strip()
        form_data["interval"] = str(request.form.get("interval", form_data["interval"])).strip()
        form_data["episodes"] = int(request.form.get("episodes", form_data["episodes"]))
        form_data["paper_only"] = _to_bool(request.form.get("paper_only", False))

        run_cfg = dict(cfg)
        run_cfg["data_source"] = "yahoo"
        run_cfg["ticker"] = form_data["ticker"]
        run_cfg["start_date"] = form_data["start_date"]
        run_cfg["end_date"] = form_data["end_date"]
        run_cfg["interval"] = form_data["interval"]
        run_cfg["run_mode"] = "paper_only" if form_data["paper_only"] else "full"

        bootstrap_job_id = _create_training_job(run_cfg, int(form_data["episodes"]))

    return render_template("index.html", form_data=form_data, bootstrap_job_id=bootstrap_job_id)


@app.route("/api/run-training", methods=["POST"])
def run_training():
    cfg = load_config(Path("configs/default.yaml"))
    payload = request.get_json(silent=True) or {}

    ticker = str(payload.get("ticker", cfg.get("ticker", "AAPL"))).strip().upper()
    start_date = str(payload.get("start_date", cfg.get("start_date", "2018-01-01"))).strip()
    end_date = str(payload.get("end_date", cfg.get("end_date", "2025-01-01"))).strip()
    interval = str(payload.get("interval", cfg.get("interval", "1d"))).strip()
    episodes = int(payload.get("episodes", 10))
    paper_only = _to_bool(payload.get("paper_only", False))

    run_cfg = dict(cfg)
    run_cfg["data_source"] = "yahoo"
    run_cfg["ticker"] = ticker
    run_cfg["start_date"] = start_date
    run_cfg["end_date"] = end_date
    run_cfg["interval"] = interval
    run_cfg["run_mode"] = "paper_only" if paper_only else "full"

    job_id = _create_training_job(run_cfg, episodes)

    return jsonify({"job_id": job_id}), 202


@app.route("/api/run-status/<job_id>", methods=["GET"])
def run_status(job_id: str):
    with RUNS_LOCK:
        run = RUNS.get(job_id)
        if run is None:
            return jsonify({"error": "Run not found."}), 404
        return jsonify(run), 200


@app.route("/api/live-price", methods=["GET"])
def live_price():
    ticker = request.args.get("ticker", "AAPL").strip().upper()
    try:
        frame = yf.download(
            ticker,
            period="1d",
            interval="1m",
            progress=False,
            auto_adjust=False,
        )
        if frame is None or frame.empty:
            return jsonify({"ticker": ticker, "points": [], "error": "No live data found."}), 200

        if hasattr(frame.columns, "levels"):
            frame.columns = [str(col[0]).lower() for col in frame.columns]
        else:
            frame.columns = [str(col).lower() for col in frame.columns]
        frame = frame.reset_index()
        frame.columns = [str(col).lower() for col in frame.columns]

        if "datetime" in frame.columns:
            time_col = "datetime"
        elif "date" in frame.columns:
            time_col = "date"
        else:
            time_col = frame.columns[0]
        close_col = "close" if "close" in frame.columns else frame.columns[-2]

        points = []
        for _, row in frame.tail(180).iterrows():
            ts = row[time_col]
            points.append(
                {
                    "t": str(ts),
                    "close": float(row[close_col]),
                }
            )
        return jsonify({"ticker": ticker, "points": points}), 200
    except Exception as exc:
        return jsonify({"ticker": ticker, "points": [], "error": str(exc)}), 200


if __name__ == "__main__":
    app.run(debug=True)
