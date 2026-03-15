from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from backtests.paper_trading import PaperTradingConfig, run_paper_trading
from data.pipeline import (
    add_features,
    generate_synthetic_prices,
    load_yahoo_prices,
    save_processed,
    train_test_split_time,
)
from environments.trading_env import TradingConfig, TradingEnv
from models.dqn_agent import DQNAgent, DQNConfig


def run_episode(env: TradingEnv, agent: DQNAgent, train: bool) -> tuple[float, float]:
    obs, _ = env.reset()
    done = False
    ep_reward = 0.0
    last_equity = env.config.initial_cash
    while not done:
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if train:
            agent.add_transition(obs, action, reward, next_obs, done)
            agent.maybe_train()
        obs = next_obs
        ep_reward += reward
        last_equity = info["equity"]
    return ep_reward, float(last_equity)


def _position_to_signal(prev_pos: int, new_pos: int) -> str:
    if prev_pos != 1 and new_pos == 1:
        return "BUY"
    if prev_pos == 1 and new_pos != 1:
        return "SELL"
    if prev_pos != -1 and new_pos == -1:
        return "SHORT"
    if prev_pos == -1 and new_pos != -1:
        return "COVER"
    return "HOLD"


def evaluate_with_trace(env: TradingEnv, agent: DQNAgent) -> tuple[float, float, list[dict], str]:
    obs, _ = env.reset()
    done = False
    ep_reward = 0.0
    last_equity = float(env.config.initial_cash)
    prev_pos = 0
    trace: list[dict] = []

    while not done:
        idx = env._step_idx  # noqa: SLF001 - controlled internal use for visualization
        row = env.df.iloc[idx]
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ep_reward += reward
        last_equity = float(info["equity"])

        pos = int(action) - 1
        timestamp = row.get("date", row.get("datetime", idx))
        if isinstance(timestamp, (pd.Timestamp, np.datetime64)):
            timestamp = str(pd.to_datetime(timestamp).date())

        trace.append(
            {
                "t": str(timestamp),
                "close": float(row["close"]),
                "equity": float(last_equity),
                "position": pos,
                "signal": _position_to_signal(prev_pos, pos),
            }
        )
        prev_pos = pos
        obs = next_obs

    action_map = {-1: "SHORT", 0: "HOLD", 1: "BUY"}
    return float(ep_reward), float(last_equity), trace, action_map.get(prev_pos, "HOLD")


def _build_validation_report(
    raw_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    test_df: pd.DataFrame,
    trace: list[dict],
    initial_cash: float,
) -> dict:
    timestamp_col = None
    for col in ("datetime", "date"):
        if col in raw_df.columns:
            timestamp_col = col
            break

    required_cols = ["close"]
    if {"open", "high", "low", "close"}.issubset(raw_df.columns):
        required_cols = ["open", "high", "low", "close"]

    has_required_columns = all(col in raw_df.columns for col in required_cols)
    raw_null_count = int(raw_df.isna().sum().sum())
    feat_null_count = int(feat_df.isna().sum().sum())
    price_positive = bool((raw_df["close"] > 0).all()) if "close" in raw_df.columns else False
    high_low_valid = True
    if {"high", "low"}.issubset(raw_df.columns):
        high_low_valid = bool((raw_df["high"] >= raw_df["low"]).all())

    time_sorted = True
    duplicate_timestamps = 0
    if timestamp_col is not None:
        ts = pd.to_datetime(raw_df[timestamp_col], errors="coerce")
        time_sorted = bool(ts.is_monotonic_increasing)
        duplicate_timestamps = int(ts.duplicated().sum())

    leakage_warnings: list[str] = []
    suspicious_keywords = ("future", "lead", "target", "label", "next_")
    suspicious_features = [c for c in feat_df.columns if any(k in c.lower() for k in suspicious_keywords)]
    if suspicious_features:
        leakage_warnings.append(f"Potential leakage-prone feature names found: {', '.join(suspicious_features[:5])}")

    if timestamp_col is not None and timestamp_col in feat_df.columns:
        split_idx = int(len(feat_df) * 0.8)
        train_end = pd.to_datetime(feat_df.iloc[:split_idx][timestamp_col], errors="coerce").max()
        test_start = pd.to_datetime(feat_df.iloc[split_idx:][timestamp_col], errors="coerce").min()
        if pd.notna(train_end) and pd.notna(test_start) and train_end >= test_start:
            leakage_warnings.append("Train/test timestamp overlap detected; verify split boundaries.")

    equities = np.array([float(p["equity"]) for p in trace], dtype=float)
    if len(equities) > 1:
        eq_prev = equities[:-1]
        step_returns = np.diff(equities) / np.clip(eq_prev, 1e-8, None)
    else:
        step_returns = np.array([], dtype=float)

    sharpe = 0.0
    if len(step_returns) > 1 and float(np.std(step_returns)) > 1e-12:
        sharpe = float(np.mean(step_returns) / np.std(step_returns) * np.sqrt(252.0))

    if len(equities) > 0:
        peaks = np.maximum.accumulate(equities)
        drawdowns = (equities - peaks) / np.clip(peaks, 1e-8, None)
        max_drawdown = float(np.min(drawdowns))
        final_equity = float(equities[-1])
    else:
        max_drawdown = 0.0
        final_equity = float(initial_cash)

    agent_return = (final_equity / initial_cash - 1.0) if initial_cash > 0 else 0.0

    win_steps = 0
    active_steps = 0
    for i in range(1, len(trace)):
        prev_pos = int(trace[i - 1]["position"])
        prev_eq = float(trace[i - 1]["equity"])
        curr_eq = float(trace[i]["equity"])
        if prev_pos != 0:
            active_steps += 1
            if curr_eq > prev_eq:
                win_steps += 1
    win_rate = (win_steps / active_steps) if active_steps > 0 else 0.0

    buy_hold_return = 0.0
    if len(test_df) > 1 and "close" in test_df.columns:
        start_close = float(test_df.iloc[0]["close"])
        end_close = float(test_df.iloc[-1]["close"])
        if start_close > 0:
            buy_hold_return = end_close / start_close - 1.0
    buy_hold_equity = float(initial_cash * (1.0 + buy_hold_return))
    excess_return = float(agent_return - buy_hold_return)

    return {
        "data_quality": {
            "has_required_columns": has_required_columns,
            "raw_null_count": raw_null_count,
            "feature_null_count": feat_null_count,
            "time_sorted": time_sorted,
            "duplicate_timestamps": duplicate_timestamps,
            "price_positive": price_positive,
            "high_low_valid": high_low_valid,
        },
        "leakage_warnings": leakage_warnings,
        "performance": {
            "agent_return_pct": float(agent_return * 100.0),
            "sharpe": sharpe,
            "max_drawdown_pct": float(max_drawdown * 100.0),
            "win_rate_pct": float(win_rate * 100.0),
        },
        "baseline_comparison": {
            "buy_hold_return_pct": float(buy_hold_return * 100.0),
            "buy_hold_equity": buy_hold_equity,
            "excess_return_pct": float(excess_return * 100.0),
        },
    }


def train_and_evaluate(
    cfg: dict,
    episodes: int,
    logger: Callable[[str], None] | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> dict:
    def log(message: str) -> None:
        if logger is not None:
            logger(message)

    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    source_used = "synthetic"

    data_source = str(cfg.get("data_source", "yahoo")).lower()
    if data_source == "yahoo":
        ticker = str(cfg.get("ticker", "AAPL"))
        start = str(cfg.get("start_date", "2018-01-01"))
        end = str(cfg.get("end_date", "2025-01-01"))
        interval = str(cfg.get("interval", "1d"))
        try:
            raw_df = load_yahoo_prices(
                ticker=ticker,
                start=start,
                end=end,
                interval=interval,
            )
            source_used = "yahoo"
            log(f"Loaded Yahoo Finance data: ticker={ticker} interval={interval} rows={len(raw_df)}")
        except Exception as exc:
            log(f"Yahoo download failed ({exc}). Falling back to synthetic prices.")
            raw_df = generate_synthetic_prices(
                n_steps=int(cfg.get("n_steps", 1800)),
                seed=seed,
            )
    else:
        raw_df = generate_synthetic_prices(
            n_steps=int(cfg.get("n_steps", 1800)),
            seed=seed,
        )

    feat_df = add_features(raw_df)
    processed_path = Path("data/processed/features.csv")
    save_processed(feat_df, processed_path)
    bundle = train_test_split_time(feat_df, train_ratio=float(cfg.get("train_ratio", 0.8)))

    env_cfg = TradingConfig(
        initial_cash=float(cfg.get("initial_cash", 10_000)),
        fee_bps=float(cfg.get("fee_bps", 5.0)),
    )
    train_env = TradingEnv(bundle.train_df, config=env_cfg)
    test_env = TradingEnv(bundle.test_df, config=env_cfg)

    dqn_cfg = DQNConfig(
        gamma=float(cfg.get("gamma", 0.99)),
        lr=float(cfg.get("lr", 1e-3)),
        batch_size=int(cfg.get("batch_size", 64)),
    )
    obs_dim = train_env.observation_space.shape[0]
    n_actions = train_env.action_space.n
    agent = DQNAgent(obs_dim, n_actions, config=dqn_cfg)
    run_mode = str(cfg.get("run_mode", "full")).lower()
    model_path = Path(str(cfg.get("model_path", "models/latest_dqn.pt")))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    train_history: list[dict] = []
    if run_mode == "paper_only":
        if not model_path.exists():
            raise FileNotFoundError(
                f"Paper-only mode requires a saved model at '{model_path.as_posix()}'. "
                "Run a full training first."
            )
        state_dict = torch.load(model_path, map_location=agent.device)
        agent.online.load_state_dict(state_dict)
        agent.target.load_state_dict(state_dict)
        log(f"Paper-only mode: loaded model from {model_path.as_posix()}")
        if progress_callback is not None:
            progress_callback(
                {
                    "episode": 1,
                    "total_episodes": 1,
                    "reward": 0.0,
                    "equity": float(env_cfg.initial_cash),
                    "epsilon": float(agent.epsilon),
                }
            )
    else:
        log("Training started...")
        for ep in range(1, episodes + 1):
            reward, equity = run_episode(train_env, agent, train=True)
            record = {
                "episode": ep,
                "reward": float(reward),
                "equity": float(equity),
                "epsilon": float(agent.epsilon),
            }
            train_history.append(record)
            if progress_callback is not None:
                progress_callback(
                    {
                        "episode": ep,
                        "total_episodes": episodes,
                        "reward": float(reward),
                        "equity": float(equity),
                        "epsilon": float(agent.epsilon),
                    }
                )
            if ep % 5 == 0 or ep == 1 or ep == episodes:
                log(
                    "[train] "
                    f"episode={ep:03d} reward={reward:+.5f} equity={equity:.2f} eps={agent.epsilon:.3f}"
                )
        torch.save(agent.online.state_dict(), model_path)
        log(f"Saved trained model to {model_path.as_posix()}")

    old_eps = agent.epsilon
    agent.epsilon = 0.0
    test_reward, test_equity, test_trace, recommendation = evaluate_with_trace(test_env, agent)
    paper_cfg = PaperTradingConfig(
        initial_cash=float(env_cfg.initial_cash),
        fee_bps=float(cfg.get("paper_fee_bps", cfg.get("fee_bps", 5.0))),
        slippage_bps=float(cfg.get("paper_slippage_bps", 2.0)),
        spread_bps=float(cfg.get("paper_spread_bps", 1.0)),
        max_position_abs=float(cfg.get("paper_max_position_abs", 1.0)),
        max_daily_loss_pct=float(cfg.get("paper_max_daily_loss_pct", 2.0)),
        max_drawdown_pct=float(cfg.get("paper_max_drawdown_pct", 20.0)),
    )
    paper_report = run_paper_trading(
        df=bundle.test_df,
        features=train_env.features,
        agent=agent,
        config=paper_cfg,
    )
    agent.epsilon = old_eps
    validation_report = _build_validation_report(
        raw_df=raw_df,
        feat_df=feat_df,
        test_df=bundle.test_df,
        trace=test_trace,
        initial_cash=float(env_cfg.initial_cash),
    )

    log(f"[test] reward={test_reward:+.5f} equity={test_equity:.2f}")
    log(
        "[validation] "
        f"sharpe={validation_report['performance']['sharpe']:.3f} "
        f"max_dd={validation_report['performance']['max_drawdown_pct']:.2f}% "
        f"excess_vs_bh={validation_report['baseline_comparison']['excess_return_pct']:.2f}%"
    )
    log(
        "[paper] "
        f"ret={paper_report['summary']['return_pct']:.2f}% "
        f"trades={paper_report['summary']['trade_count']} "
        f"risk_events={paper_report['summary']['risk_event_count']}"
    )
    log(f"Saved processed dataset to {processed_path.as_posix()}")

    return {
        "source_used": source_used,
        "run_mode": run_mode,
        "model_path": model_path.as_posix(),
        "rows": int(len(feat_df)),
        "initial_cash": float(env_cfg.initial_cash),
        "train_history": train_history,
        "test_reward": float(test_reward),
        "test_equity": float(test_equity),
        "test_trace": test_trace,
        "recommendation": recommendation,
        "paper_report": paper_report,
        "validation_report": validation_report,
        "processed_path": processed_path.as_posix(),
    }
