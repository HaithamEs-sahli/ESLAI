# ESLAI

End-to-end starter project for a trading-focused AI pipeline:

- Yahoo Finance data ingestion + feature engineering
- Gymnasium trading environment with transaction costs
- Minimal DQN agent (PyTorch)
- Train/evaluate entrypoint

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py --episodes 30
```

By default, data is downloaded from Yahoo Finance using `configs/default.yaml`:

- `ticker` (example: `AAPL`)
- `start_date` / `end_date`
- `interval` (example: `1d`)

## Web interface

Run a simple user-friendly page to launch training:

```bash
python app.py
```

Then open `http://127.0.0.1:5000/` and set:

- ticker
- date range
- interval
- episodes
- optional: paper-only mode (skip retraining, reuse last saved model)

The page now includes:

- strategy chart with BUY/SELL markers from the model's test run
- equity curve overlay
- live intraday Yahoo chart that auto-refreshes
- real-time training progress (episode counter + progress bar + status colors)
- paper-trading report with risk limits and broker-style execution costs

## Project layout

```text
ESLAI/
├── data/
│   ├── raw/
│   └── processed/
├── environments/
├── models/
├── notebooks/
├── backtests/
├── configs/
├── logs/
├── tests/
└── main.py
```

## Notes

- Default data source is Yahoo Finance via `yfinance`.
- If Yahoo download fails, the script automatically falls back to synthetic data.
