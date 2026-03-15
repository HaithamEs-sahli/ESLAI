from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PaperTradingConfig:
    initial_cash: float = 10_000.0
    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    spread_bps: float = 1.0
    max_position_abs: float = 1.0
    max_daily_loss_pct: float = 2.0
    max_drawdown_pct: float = 20.0


def _signal_from_positions(old_pos: float, new_pos: float) -> str:
    if new_pos > old_pos:
        return "BUY" if new_pos > 0 else "COVER"
    if new_pos < old_pos:
        return "SELL" if old_pos > 0 else "SHORT"
    return "HOLD"


def run_paper_trading(
    df: pd.DataFrame,
    features: list[str],
    agent,
    config: PaperTradingConfig,
) -> dict:
    if len(df) < 2:
        return {
            "enabled": True,
            "summary": {
                "final_equity": float(config.initial_cash),
                "return_pct": 0.0,
                "trade_count": 0,
                "risk_event_count": 0,
                "stopped": False,
                "current_position": "FLAT",
            },
            "risk_events": [],
            "trades": [],
            "equity_curve": [],
        }

    equity = float(config.initial_cash)
    peak_equity = equity
    current_pos = 0.0
    stopped = False
    halt_for_day = False
    current_day = None
    day_start_equity = equity

    trades: list[dict] = []
    risk_events: list[dict] = []
    equity_curve: list[dict] = []

    for i in range(len(df) - 1):
        row = df.iloc[i]
        nxt = df.iloc[i + 1]

        timestamp = row.get("date", row.get("datetime", i))
        day_key = str(pd.to_datetime(timestamp).date()) if not isinstance(timestamp, int) else str(timestamp)
        if current_day != day_key:
            current_day = day_key
            day_start_equity = equity
            halt_for_day = False

        obs = np.concatenate([row[features].to_numpy(dtype=np.float32), np.array([current_pos], dtype=np.float32)])
        action = int(agent.act(obs))
        target_pos = float(max(-config.max_position_abs, min(config.max_position_abs, action - 1)))

        if stopped or halt_for_day:
            target_pos = 0.0

        if target_pos != current_pos:
            signal = _signal_from_positions(current_pos, target_pos)
            side_cost_bps = config.slippage_bps + (config.spread_bps / 2.0)
            px = float(row["close"])
            fill_px = px * (1.0 + side_cost_bps / 10_000.0) if target_pos > current_pos else px * (1.0 - side_cost_bps / 10_000.0)
            qty = abs(target_pos - current_pos) * max(equity, 0.0) / max(fill_px, 1e-8)
            trades.append(
                {
                    "t": str(timestamp),
                    "signal": signal,
                    "target_position": float(target_pos),
                    "fill_price": float(fill_px),
                    "quantity": float(qty),
                }
            )

        p_t = float(row["close"])
        p_t1 = float(nxt["close"])
        asset_ret = p_t1 / max(p_t, 1e-8) - 1.0

        turnover = abs(target_pos - current_pos)
        fee_rate = turnover * (config.fee_bps / 10_000.0)
        slip_rate = turnover * (config.slippage_bps / 10_000.0)
        spread_rate = turnover * (config.spread_bps / 10_000.0)
        cost_rate = fee_rate + slip_rate + spread_rate

        pnl_rate = (target_pos * asset_ret) - cost_rate
        equity *= 1.0 + pnl_rate
        current_pos = target_pos

        peak_equity = max(peak_equity, equity)
        drawdown_pct = (equity / max(peak_equity, 1e-8) - 1.0) * 100.0
        day_loss_pct = (equity / max(day_start_equity, 1e-8) - 1.0) * 100.0

        if day_loss_pct <= -config.max_daily_loss_pct and not halt_for_day:
            halt_for_day = True
            risk_events.append(
                {
                    "t": str(timestamp),
                    "type": "DAILY_LOSS_LIMIT",
                    "value_pct": float(day_loss_pct),
                    "message": "Daily loss limit breached; halting trading for this day.",
                }
            )

        if drawdown_pct <= -config.max_drawdown_pct and not stopped:
            stopped = True
            risk_events.append(
                {
                    "t": str(timestamp),
                    "type": "MAX_DRAWDOWN_STOP",
                    "value_pct": float(drawdown_pct),
                    "message": "Max drawdown breached; paper trading stopped.",
                }
            )

        equity_curve.append({"t": str(timestamp), "equity": float(equity), "position": float(current_pos)})

    final_equity = float(equity)
    ret_pct = (final_equity / max(config.initial_cash, 1e-8) - 1.0) * 100.0
    pos_label = "LONG" if current_pos > 0 else "SHORT" if current_pos < 0 else "FLAT"

    return {
        "enabled": True,
        "summary": {
            "final_equity": final_equity,
            "return_pct": float(ret_pct),
            "trade_count": int(len(trades)),
            "risk_event_count": int(len(risk_events)),
            "stopped": bool(stopped),
            "current_position": pos_label,
        },
        "risk_events": risk_events[-20:],
        "trades": trades[-200:],
        "equity_curve": equity_curve,
        "config": {
            "fee_bps": float(config.fee_bps),
            "slippage_bps": float(config.slippage_bps),
            "spread_bps": float(config.spread_bps),
            "max_position_abs": float(config.max_position_abs),
            "max_daily_loss_pct": float(config.max_daily_loss_pct),
            "max_drawdown_pct": float(config.max_drawdown_pct),
        },
    }
