from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import math

import numpy as np
import pandas as pd


# =============================================================================
# Backtester V2.3
# - KRW spot, 5-minute candles
# - Completed-candle signal -> next actual candle open entry
# - ATR-based TP/SL
# - Fees and slippage on both sides
# - No leverage, no averaging down
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
BTC_TICKER = "KRW-BTC"


@dataclass
class BacktestConfig:
    initial_capital: float = 500_000.0

    # Universe / signal
    min_price: float = 100.0
    top_volume_limit: int = 30
    vol_window: int = 20
    vol_mult: float = 2.5
    min_body_ratio: float = 0.50
    max_upper_wick: float = 0.20
    atr_period: int = 14
    value_window: int = 288

    # Market filter
    btc_filter_enabled: bool = True
    btc_drop_limit_pct: float = -1.0  # percent, e.g. -1.0 means -1%
    btc_ticker: str = BTC_TICKER

    # Position / risk
    max_positions: int = 2
    risk_per_trade_pct: float = 0.005
    daily_loss_limit_pct: float = -0.01
    max_position_pct: float = 0.50
    max_hold_bars: int = 12
    min_order_krw: float = 5_000.0

    # Exit strategy
    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.0

    # Costs: each side
    fee_rate: float = 0.0005
    slippage_rate: float = 0.0005

    # Data handling
    min_history_bars: int = 30
    max_entry_delay_minutes: int = 5  # 신호 다음 5분봉이 아니면 오래된 신호 폐기


def _cfg_dict(cfg: BacktestConfig | dict[str, Any]) -> dict[str, Any]:
    return asdict(cfg) if isinstance(cfg, BacktestConfig) else dict(cfg)


def _to_kst_index(index: pd.Index) -> pd.DatetimeIndex:
    """Naive timestamps are interpreted as KST; aware timestamps are converted to KST."""
    idx = pd.DatetimeIndex(pd.to_datetime(index, errors="coerce"))
    if idx.isna().any():
        raise ValueError("인덱스에 날짜로 변환할 수 없는 timestamp가 있습니다.")
    if idx.tz is None:
        return idx.tz_localize("Asia/Seoul")
    return idx.tz_convert("Asia/Seoul")


def _validate_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: 필수 컬럼 누락 {missing}")

    out = df.copy()
    out.index = _to_kst_index(out.index)
    out = out[~out.index.duplicated(keep="last")].sort_index()

    for col in required + (["value"] if "value" in out.columns else []):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if "value" not in out.columns:
        out["value"] = out["close"] * out["volume"]
    else:
        # Fill missing turnover values with close * volume, but preserve valid API values.
        out["value"] = out["value"].fillna(out["close"] * out["volume"])

    # Invalid candles are removed rather than silently repaired.
    valid = (
        out[required].notna().all(axis=1)
        & (out[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (out["volume"] >= 0)
        & (out["value"] >= 0)
        & (out["high"] >= out["low"])
        & (out["high"] >= out[["open", "close"]].max(axis=1))
        & (out["low"] <= out[["open", "close"]].min(axis=1))
    )
    out = out.loc[valid].copy()
    return out


# =============================================================================
# 1. Data loading and indicators
# =============================================================================

def load_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    tickers: list[str] | None = None,
    interval: str = "minute5",
    min_history_bars: int = 30,
) -> dict[str, pd.DataFrame]:
    """Load <ticker>_<interval>.csv files from the data directory."""
    target_dir = Path(data_dir)
    if not target_dir.exists():
        print(f"[오류] 데이터 디렉터리가 없습니다: {target_dir}")
        return {}

    files = (
        [target_dir / f"{ticker}_{interval}.csv" for ticker in tickers]
        if tickers
        else sorted(target_dir.glob(f"*_{interval}.csv"))
    )

    data_map: dict[str, pd.DataFrame] = {}
    for path in files:
        if not path.exists():
            print(f"[경고] 파일 없음: {path.name}")
            continue

        ticker = path.stem.removesuffix(f"_{interval}")
        try:
            raw = pd.read_csv(path, index_col=0, parse_dates=True)
            df = _validate_ohlcv(raw, ticker)
        except Exception as exc:
            print(f"[경고] {path.name} 로드/검증 실패: {exc}")
            continue

        if len(df) < min_history_bars:
            print(f"[경고] 캔들 수 부족: {ticker} ({len(df)}개)")
            continue

        data_map[ticker] = df

    return data_map


def calculate_indicators(
    df: pd.DataFrame,
    vol_window: int = 20,
    atr_period: int = 14,
    value_window: int = 288,
) -> pd.DataFrame:
    """Calculate indicators using completed candles only."""
    data = df.copy()

    data["avg_vol"] = data["volume"].shift(1).rolling(
        window=vol_window, min_periods=vol_window
    ).mean()
    data["vol_ratio"] = np.where(
        data["avg_vol"] > 0,
        data["volume"] / data["avg_vol"],
        np.nan,
    )

    candle_range = data["high"] - data["low"]
    body = data["close"] - data["open"]
    upper_wick = data["high"] - data[["open", "close"]].max(axis=1)

    data["is_bullish"] = data["close"] > data["open"]
    data["body_ratio"] = np.where(
        candle_range > 0, body.abs() / candle_range, 0.0
    )
    data["upper_wick_ratio"] = np.where(
        candle_range > 0, upper_wick / candle_range, 1.0
    )

    prev_close = data["close"].shift(1)
    true_range = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - prev_close).abs(),
            (data["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Simple rolling ATR, consistent with the original implementation.
    data["atr"] = true_range.rolling(
        window=atr_period, min_periods=atr_period
    ).mean()

    data["rolling_value_288"] = data["value"].rolling(
        window=value_window, min_periods=value_window
    ).sum()

    return data


def prepare_data(
    data_map: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    return {
        ticker: calculate_indicators(
            df,
            vol_window=int(cfg.get("vol_window", 20)),
            atr_period=int(cfg.get("atr_period", 14)),
            value_window=int(cfg.get("value_window", 288)),
        )
        for ticker, df in data_map.items()
    }


# =============================================================================
# 2. Market filter and signal generation
# =============================================================================

def _latest_row_at_or_before(
    df: pd.DataFrame, timestamp: pd.Timestamp
) -> pd.Series | None:
    pos = df.index.searchsorted(timestamp, side="right") - 1
    if pos < 0:
        return None
    return df.iloc[pos]


def is_btc_market_safe(
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
) -> bool:
    """Reject new signals when BTC's latest completed 5m/15m move is too weak."""
    if not cfg.get("btc_filter_enabled", True):
        return True

    btc_ticker = str(cfg.get("btc_ticker", BTC_TICKER))
    if btc_ticker not in ind_map:
        # Missing BTC data must not silently disable a required safety filter.
        return False

    btc = ind_map[btc_ticker]
    pos = btc.index.searchsorted(timestamp, side="right") - 1
    if pos < 3:
        return False

    latest_close = float(btc.iloc[pos]["close"])
    close_5m_ago = float(btc.iloc[pos - 1]["close"])
    close_15m_ago = float(btc.iloc[pos - 3]["close"])
    if min(latest_close, close_5m_ago, close_15m_ago) <= 0:
        return False

    drop_5m = (latest_close / close_5m_ago - 1.0) * 100.0
    drop_15m = (latest_close / close_15m_ago - 1.0) * 100.0
    limit = float(cfg.get("btc_drop_limit_pct", -1.0))

    return drop_5m > limit and drop_15m > limit


def generate_signals(
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Rank the whole available universe by trailing 288-bar turnover first,
    then apply the candle/volume conditions to the top N.
    """
    if not is_btc_market_safe(ind_map, timestamp, cfg):
        return []

    top_n = int(cfg.get("top_volume_limit", 30))
    vol_mult = float(cfg.get("vol_mult", 2.5))
    min_body = float(cfg.get("min_body_ratio", 0.50))
    max_wick = float(cfg.get("max_upper_wick", 0.20))
    min_price = float(cfg.get("min_price", 100.0))
    btc_ticker = str(cfg.get("btc_ticker", BTC_TICKER))

    ranked: list[tuple[str, float, pd.Series]] = []
    for ticker, df in ind_map.items():
        if ticker == btc_ticker or timestamp not in df.index:
            continue

        row = df.loc[timestamp]
        value_288 = row["rolling_value_288"]
        if pd.isna(value_288) or float(value_288) <= 0:
            continue
        if float(row["close"]) < min_price:
            continue

        ranked.append((ticker, float(value_288), row))

    ranked.sort(key=lambda item: (-item[1], item[0]))
    selected = ranked[:top_n]

    signals: list[dict[str, Any]] = []
    for ticker, value_288, row in selected:
        atr = row["atr"]
        vol_ratio = row["vol_ratio"]

        if pd.isna(atr) or float(atr) <= 0:
            continue
        if pd.isna(vol_ratio):
            continue

        if (
            bool(row["is_bullish"])
            and float(vol_ratio) >= vol_mult
            and float(row["body_ratio"]) >= min_body
            and float(row["upper_wick_ratio"]) <= max_wick
        ):
            signals.append(
                {
                    "ticker": ticker,
                    "signal_time": timestamp,
                    "vol_ratio": float(vol_ratio),
                    "val_288": value_288,
                    "atr": float(atr),
                }
            )

    signals.sort(
        key=lambda x: (-x["vol_ratio"], -x["val_288"], x["ticker"])
    )
    return signals


def build_entry_schedule(
    ind_map: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> dict[pd.Timestamp, list[dict[str, Any]]]:
    """
    For each completed signal candle, schedule entry at that ticker's next
    actual available candle open. This avoids assuming every ticker has
    perfectly synchronized/no-gap timestamps.
    """
    schedule: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    all_times = sorted(set().union(*(df.index for df in ind_map.values())))

    for signal_time in all_times:
        signals = generate_signals(ind_map, signal_time, cfg)
        for signal in signals:
            ticker = signal["ticker"]
            ticker_index = ind_map[ticker].index
            next_pos = ticker_index.searchsorted(signal_time, side="right")
            if next_pos >= len(ticker_index):
                continue
            entry_time = ticker_index[next_pos]

            # 종목 데이터에 캔들 공백이 있으면 오래된 신호를 뒤늦게 체결하지 않는다.
            max_delay = int(cfg.get("max_entry_delay_minutes", 5))
            delay_minutes = (entry_time - signal_time).total_seconds() / 60.0
            if delay_minutes <= 0 or delay_minutes > max_delay:
                continue

            item = dict(signal)
            item["entry_time"] = entry_time
            schedule.setdefault(entry_time, []).append(item)

    for timestamp in schedule:
        schedule[timestamp].sort(
            key=lambda x: (-x["vol_ratio"], -x["val_288"], x["ticker"])
        )
    return schedule


# =============================================================================
# 3. Entry and exit simulation
# =============================================================================

def simulate_entry(
    ticker: str,
    entry_time: pd.Timestamp,
    open_price: float,
    atr: float,
    equity: float,
    cash: float,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any] | None, float]:
    """Size a long spot position using planned stop-loss risk after costs."""
    fee = float(cfg.get("fee_rate", 0.0005))
    slip = float(cfg.get("slippage_rate", 0.0005))
    risk_pct = float(cfg.get("risk_per_trade_pct", 0.005))
    allocation_pct = float(cfg.get("max_position_pct", 0.50))
    tp_mult = float(cfg.get("tp_atr_mult", 2.0))
    sl_mult = float(cfg.get("sl_atr_mult", 1.0))
    min_order = float(cfg.get("min_order_krw", 5_000.0))

    if open_price <= 0 or atr <= 0 or equity <= 0 or cash <= 0:
        return None, cash

    buy_fill = open_price * (1.0 + slip)
    tp_trigger = buy_fill + atr * tp_mult
    sl_trigger = buy_fill - atr * sl_mult
    if sl_trigger <= 0:
        return None, cash

    # Entry and stop-exit costs are both included in planned risk.
    stop_sell_fill = sl_trigger * (1.0 - slip)
    entry_cost_per_unit = buy_fill * (1.0 + fee)
    stop_proceeds_per_unit = stop_sell_fill * (1.0 - fee)
    loss_per_unit = entry_cost_per_unit - stop_proceeds_per_unit

    if loss_per_unit <= 0 or entry_cost_per_unit <= 0:
        return None, cash

    risk_budget = equity * risk_pct
    risk_limited_notional = risk_budget / (loss_per_unit / entry_cost_per_unit)
    allocation_limited_notional = equity * allocation_pct
    cash_limited_notional = cash / (1.0 + fee)

    notional = min(
        risk_limited_notional,
        allocation_limited_notional,
        cash_limited_notional,
    )
    if notional < min_order:
        return None, cash

    qty = notional / buy_fill
    total_cost = notional * (1.0 + fee)
    if total_cost > cash + 1e-8:
        return None, cash

    position = {
        "ticker": ticker,
        "entry_time": entry_time,
        "entry_price": buy_fill,
        "qty": qty,
        "total_cost": total_cost,
        "tp_price": tp_trigger,
        "sl_price": sl_trigger,
        "hold_bars": 0,
        "signal_time": None,
    }
    return position, cash - total_cost


def simulate_exit(
    pos: dict[str, Any],
    bar: pd.Series,
    bar_time: pd.Timestamp,
    is_entry_bar: bool,
    cfg: dict[str, Any],
    force_reason: str | None = None,
) -> tuple[bool, dict[str, Any] | None, float]:
    """
    Intrabar ambiguity is resolved conservatively: SL wins if TP and SL
    are both touched in the same candle. Later candles check opening gaps first.
    max_hold_bars includes the entry candle.
    """
    fee = float(cfg.get("fee_rate", 0.0005))
    slip = float(cfg.get("slippage_rate", 0.0005))

    o = float(bar["open"])
    h = float(bar["high"])
    low = float(bar["low"])
    c = float(bar["close"])

    reason: str | None = None
    raw_exit: float | None = None

    if not is_entry_bar:
        if o <= pos["sl_price"]:
            reason, raw_exit = "SL", o
        elif o >= pos["tp_price"]:
            reason, raw_exit = "TP", o

    if reason is None:
        hit_sl = low <= pos["sl_price"]
        hit_tp = h >= pos["tp_price"]
        if hit_sl:
            reason, raw_exit = "SL", pos["sl_price"]
        elif hit_tp:
            reason, raw_exit = "TP", pos["tp_price"]

    if reason is None:
        max_hold = int(cfg.get("max_hold_bars", 12))
        if pos["hold_bars"] >= max_hold:
            reason, raw_exit = "TIMEOUT", c

    # END_OF_TEST is a fallback: normal SL/TP/TIMEOUT rules still apply on the final bar.
    if reason is None and force_reason:
        reason, raw_exit = force_reason, c

    if reason is None or raw_exit is None:
        return False, None, 0.0

    sell_fill = raw_exit * (1.0 - slip)
    proceeds = pos["qty"] * sell_fill * (1.0 - fee)
    net_pnl = proceeds - pos["total_cost"]
    net_return = net_pnl / pos["total_cost"] * 100.0

    record = {
        "ticker": pos["ticker"],
        "signal_time": pos.get("signal_time"),
        "entry_time": pos["entry_time"],
        "exit_time": bar_time,
        "hold_bars": pos["hold_bars"],
        "entry_price": round(pos["entry_price"], 8),
        "raw_exit_price": round(raw_exit, 8),
        "exit_price": round(sell_fill, 8),
        "qty": round(pos["qty"], 10),
        "total_cost": round(pos["total_cost"], 2),
        "proceeds": round(proceeds, 2),
        "net_pnl": round(net_pnl, 2),
        "net_ret_pct": round(net_return, 4),
        "reason": reason,
    }
    return True, record, proceeds


# =============================================================================
# 4. Equity, risk controls, and portfolio management
# =============================================================================

def calculate_equity(
    cash: float,
    positions: dict[str, dict[str, Any]],
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
    price_field: str = "close",
) -> float:
    """
    Estimated liquidation equity: cash + position value after hypothetical
    exit slippage and fee. Uses the latest candle at or before timestamp.
    """
    fee = float(cfg.get("fee_rate", 0.0005))
    slip = float(cfg.get("slippage_rate", 0.0005))
    position_value = 0.0

    for ticker, pos in positions.items():
        ticker_df = ind_map[ticker]
        if timestamp in ticker_df.index:
            row = ticker_df.loc[timestamp]
            mark = float(row[price_field])
        else:
            # If this ticker has no candle at this portfolio timestamp,
            # carry forward its last known close, never a future candle.
            row = _latest_row_at_or_before(ticker_df, timestamp)
            mark = pos["entry_price"] if row is None else float(row["close"])

        liquidation_value = pos["qty"] * mark * (1.0 - slip) * (1.0 - fee)
        position_value += liquidation_value

    return cash + position_value


def _calculate_open_equity(
    state: dict[str, Any],
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
) -> float:
    """Mark existing holdings at current candle open before intrabar processing."""
    return calculate_equity(
        state["cash"], state["positions"], ind_map, timestamp, cfg, "open"
    )


def manage_positions(
    timestamp: pd.Timestamp,
    scheduled_signals: list[dict[str, Any]],
    ind_map: dict[str, pd.DataFrame],
    state: dict[str, Any],
    cfg: dict[str, Any],
    is_last_bar: bool = False,
) -> None:
    """
    Processing order:
      1) New KST day: establish daily starting equity
      2) Check daily stop using current open marks
      3) Process existing positions' exits
      4) Open new positions if daily stop is not active
      5) Check new positions against their entry candle
      6) Record close-based liquidation equity

    Cash released by exits on this candle is NOT reused for a new entry on
    the same candle. This avoids assuming an intrabar ordering that OHLC data
    cannot prove.
    """
    daily_limit = float(cfg.get("daily_loss_limit_pct", -0.01))
    max_positions = int(cfg.get("max_positions", 2))
    bar_date = timestamp.tz_convert("Asia/Seoul").date()

    if state["current_date"] != bar_date:
        state["current_date"] = bar_date
        state["daily_start_equity"] = state["last_equity"]
        state["daily_stop_active"] = False

    # Use open marks for the decision to allow entries at this candle's open.
    open_equity = _calculate_open_equity(state, ind_map, timestamp, cfg)
    daily_return_open = (
        open_equity / state["daily_start_equity"] - 1.0
        if state["daily_start_equity"] > 0
        else 0.0
    )
    if daily_return_open <= daily_limit:
        state["daily_stop_active"] = True

    # Existing cash is the maximum cash that may fund new entries this bar.
    # Exit proceeds generated later in this candle are deliberately excluded.
    entry_cash_remaining = state["cash"]

    # Existing positions first.
    for ticker in list(state["positions"].keys()):
        if timestamp not in ind_map[ticker].index:
            continue

        pos = state["positions"][ticker]
        pos["hold_bars"] += 1  # entry candle is bar 1
        bar = ind_map[ticker].loc[timestamp]
        force_reason = "END_OF_TEST" if is_last_bar else None

        closed, record, proceeds = simulate_exit(
            pos=pos,
            bar=bar,
            bar_time=timestamp,
            is_entry_bar=False,
            cfg=cfg,
            force_reason=force_reason,
        )
        if closed and record is not None:
            state["cash"] += proceeds
            state["trades"].append(record)
            del state["positions"][ticker]

    # No new positions on the final timestamp.
    if not is_last_bar and not state["daily_stop_active"]:
        for signal in scheduled_signals:
            if len(state["positions"]) >= max_positions:
                break

            ticker = signal["ticker"]
            if ticker in state["positions"]:
                continue
            if timestamp not in ind_map[ticker].index:
                continue

            # 신호 발생 후 실제 진입 시점까지 BTC가 급락했다면 진입을 취소한다.
            if not is_btc_market_safe(ind_map, timestamp, cfg):
                continue

            # Limit available funds to cash held before this candle's exits.
            available_for_entries = min(state["cash"], entry_cash_remaining)
            if available_for_entries <= 0:
                break

            open_price = float(ind_map[ticker].loc[timestamp, "open"])
            current_equity = _calculate_open_equity(
                state, ind_map, timestamp, cfg
            )

            position, cash_after = simulate_entry(
                ticker=ticker,
                entry_time=timestamp,
                open_price=open_price,
                atr=float(signal["atr"]),
                equity=current_equity,
                cash=available_for_entries,
                cfg=cfg,
            )
            if position is None:
                continue

            position["signal_time"] = signal["signal_time"]
            spent_cash = available_for_entries - cash_after
            state["cash"] -= spent_cash
            entry_cash_remaining -= spent_cash
            state["positions"][ticker] = position

            # Check the newly opened position against the same candle's range.
            position["hold_bars"] = 1
            bar = ind_map[ticker].loc[timestamp]
            closed, record, proceeds = simulate_exit(
                pos=position,
                bar=bar,
                bar_time=timestamp,
                is_entry_bar=True,
                cfg=cfg,
            )
            if closed and record is not None:
                state["cash"] += proceeds
                state["trades"].append(record)
                del state["positions"][ticker]

    close_equity = calculate_equity(
        state["cash"], state["positions"], ind_map, timestamp, cfg, "close"
    )
    state["last_equity"] = close_equity

    daily_return_close = (
        close_equity / state["daily_start_equity"] - 1.0
        if state["daily_start_equity"] > 0
        else 0.0
    )
    if daily_return_close <= daily_limit:
        state["daily_stop_active"] = True

    state["equity_records"].append(
        {
            "timestamp": timestamp,
            "cash": round(state["cash"], 2),
            "equity": round(close_equity, 2),
            "open_positions": len(state["positions"]),
            "daily_return_pct": round(daily_return_close * 100.0, 4),
            "daily_stop_active": state["daily_stop_active"],
        }
    )


# =============================================================================
# 5. Metrics and backtest runner
# =============================================================================

def calculate_metrics(
    trades_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    initial_capital: float,
    strategy_name: str = "V2.3",
) -> dict[str, Any]:
    """Calculate trade statistics and MDD including initial capital."""
    if equity_df.empty:
        equity_values = pd.Series([initial_capital], dtype=float)
    else:
        equity_values = pd.concat(
            [
                pd.Series([initial_capital], dtype=float),
                equity_df["equity"].astype(float).reset_index(drop=True),
            ],
            ignore_index=True,
        )

    final_equity = float(equity_values.iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0
    peak = equity_values.cummax()
    drawdown = (equity_values / peak - 1.0) * 100.0
    mdd = float(drawdown.min())

    base = {
        "전략": strategy_name,
        "거래수": int(len(trades_df)),
        "승률(%)": 0.0,
        "ProfitFactor": 0.0,
        "평균손익비": 0.0,
        "평균수익(%)": 0.0,
        "누적수익(%)": round(total_return_pct, 2),
        "최종자산": round(final_equity, 2),
        "MDD(%)": round(mdd, 2),
        "TP(%)": 0.0,
        "SL(%)": 0.0,
        "TIMEOUT(%)": 0.0,
        "END_OF_TEST(%)": 0.0,
    }
    if trades_df.empty:
        return base

    wins = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"]
    losses = trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"]
    gross_profit = float(wins.sum())
    gross_loss = abs(float(losses.sum()))

    base["승률(%)"] = round(len(wins) / len(trades_df) * 100.0, 2)
    base["ProfitFactor"] = (
        round(gross_profit / gross_loss, 3)
        if gross_loss > 0
        else (float("inf") if gross_profit > 0 else 0.0)
    )

    avg_win = float(wins.mean()) if not wins.empty else 0.0
    avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
    base["평균손익비"] = (
        round(avg_win / avg_loss, 3)
        if avg_loss > 0
        else (float("inf") if avg_win > 0 else 0.0)
    )
    base["평균수익(%)"] = round(float(trades_df["net_ret_pct"].mean()), 4)

    reasons = trades_df["reason"].value_counts(normalize=True) * 100.0
    for reason in ["TP", "SL", "TIMEOUT", "END_OF_TEST"]:
        base[f"{reason}(%)"] = round(float(reasons.get(reason, 0.0)), 2)

    return base


def run_backtest(
    data_map: dict[str, pd.DataFrame],
    cfg: BacktestConfig | dict[str, Any] | None = None,
    strategy_name: str = "V2.3",
    prepared: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run one portfolio-level backtest."""
    if not data_map:
        return {}, pd.DataFrame(), pd.DataFrame()

    cfg_dict = _cfg_dict(cfg or BacktestConfig())

    if float(cfg_dict.get("initial_capital", 0)) <= 0:
        raise ValueError("initial_capital은 0보다 커야 합니다.")
    if int(cfg_dict.get("top_volume_limit", 0)) <= 0:
        raise ValueError("top_volume_limit은 1 이상이어야 합니다.")
    if int(cfg_dict.get("max_positions", 0)) <= 0:
        raise ValueError("max_positions는 1 이상이어야 합니다.")
    if not 0 <= float(cfg_dict.get("fee_rate", 0)) < 1:
        raise ValueError("fee_rate는 0 이상 1 미만이어야 합니다.")
    if not 0 <= float(cfg_dict.get("slippage_rate", 0)) < 1:
        raise ValueError("slippage_rate는 0 이상 1 미만이어야 합니다.")
    if float(cfg_dict.get("risk_per_trade_pct", 0)) <= 0:
        raise ValueError("risk_per_trade_pct는 0보다 커야 합니다.")
    if float(cfg_dict.get("max_position_pct", 0)) <= 0:
        raise ValueError("max_position_pct는 0보다 커야 합니다.")

    ind_map = data_map if prepared else prepare_data(data_map, cfg_dict)

    if not ind_map:
        return {}, pd.DataFrame(), pd.DataFrame()

    all_timestamps = sorted(set().union(*(df.index for df in ind_map.values())))
    if not all_timestamps:
        return {}, pd.DataFrame(), pd.DataFrame()

    entry_schedule = build_entry_schedule(ind_map, cfg_dict)

    initial = float(cfg_dict.get("initial_capital", 500_000.0))
    state: dict[str, Any] = {
        "cash": initial,
        "last_equity": initial,
        "current_date": None,
        "daily_start_equity": initial,
        "daily_stop_active": False,
        "positions": {},
        "trades": [],
        "equity_records": [],
    }

    for idx, timestamp in enumerate(all_timestamps):
        manage_positions(
            timestamp=timestamp,
            scheduled_signals=entry_schedule.get(timestamp, []),
            ind_map=ind_map,
            state=state,
            cfg=cfg_dict,
            is_last_bar=(idx == len(all_timestamps) - 1),
        )

    trades_df = pd.DataFrame(state["trades"])
    equity_df = pd.DataFrame(state["equity_records"])
    summary = calculate_metrics(
        trades_df,
        equity_df,
        initial,
        strategy_name,
    )
    return summary, trades_df, equity_df


# =============================================================================
# 6. Parameter comparison
# =============================================================================

def compare_parameters(
    data_map: dict[str, pd.DataFrame],
    base_cfg: BacktestConfig | dict[str, Any],
    param_grid: list[dict[str, Any]],
    slippage_scenarios: list[float] | None = None,
) -> pd.DataFrame:
    """Compare parameter sets and per-side slippage assumptions."""
    base = _cfg_dict(base_cfg)
    if slippage_scenarios is None:
        slippage_scenarios = [0.0005, 0.0010, 0.0015]

    prepared_map = prepare_data(data_map, base)
    rows: list[dict[str, Any]] = []

    for slip in slippage_scenarios:
        for params in param_grid:
            cfg = {
                **base,
                **{k: v for k, v in params.items() if k != "name"},
                "slippage_rate": float(slip),
            }
            strategy_name = (
                f"{params.get('name', 'Scenario')} "
                f"(Slip {slip * 100:.2f}% each side)"
            )
            summary, _, _ = run_backtest(
                prepared_map,
                cfg,
                strategy_name=strategy_name,
                prepared=True,
            )
            if summary:
                rows.append(summary)

    return pd.DataFrame(rows)


# =============================================================================
# 7. Main
# =============================================================================

if __name__ == "__main__":
    config = BacktestConfig()

    raw_data = load_data(
        DEFAULT_DATA_DIR,
        interval="minute5",
        min_history_bars=config.min_history_bars,
    )
    if not raw_data:
        print("[중단] 로드된 캔들 데이터가 없습니다.")
        raise SystemExit(1)

    if config.btc_filter_enabled and config.btc_ticker not in raw_data:
        print(
            f"[중단] BTC 필터가 활성화되어 있지만 "
            f"{config.btc_ticker} 데이터가 없습니다."
        )
        raise SystemExit(1)

    print(f"=== 로드 종목: {len(raw_data)}개 ===")
    print(
        "※ 주의: 과거 상장폐지 종목 및 과거 호가 데이터가 부족하면 "
        "생존 편향·스프레드 편향이 남습니다."
    )
    print(
        "※ 슬리피지는 편도 비용 가정이며, 실제 체결 품질을 보장하지 않습니다."
    )
    print(
        "※ 현재 CSV OHLCV만으로는 진입 시점 스프레드 0.30% 필터를 검증할 수 없어 "
        "미적용 상태입니다. 실전 전 호가 데이터 기반 검증이 필요합니다."
    )

    param_grid = [
        {
            "name": "V2.3 기본",
            "vol_mult": 2.5,
            "min_body_ratio": 0.50,
            "max_upper_wick": 0.20,
            "tp_atr_mult": 2.0,
            "sl_atr_mult": 1.0,
        },
        {
            "name": "A. 거래량 2.0x",
            "vol_mult": 2.0,
            "min_body_ratio": 0.50,
            "max_upper_wick": 0.20,
            "tp_atr_mult": 2.0,
            "sl_atr_mult": 1.0,
        },
        {
            "name": "B. 거래량 3.0x",
            "vol_mult": 3.0,
            "min_body_ratio": 0.50,
            "max_upper_wick": 0.20,
            "tp_atr_mult": 2.0,
            "sl_atr_mult": 1.0,
        },
        {
            "name": "C. TP1.5/SL1.0",
            "vol_mult": 2.5,
            "min_body_ratio": 0.50,
            "max_upper_wick": 0.20,
            "tp_atr_mult": 1.5,
            "sl_atr_mult": 1.0,
        },
        {
            "name": "D. TP3.0/SL1.0",
            "vol_mult": 2.5,
            "min_body_ratio": 0.50,
            "max_upper_wick": 0.20,
            "tp_atr_mult": 3.0,
            "sl_atr_mult": 1.0,
        },
        {
            "name": "E. 손절폭 확대",
            "vol_mult": 2.5,
            "min_body_ratio": 0.50,
            "max_upper_wick": 0.20,
            "tp_atr_mult": 2.0,
            "sl_atr_mult": 1.5,
        },
    ]

    base_cfg = asdict(config)
    summary, trades, equity = run_backtest(
        raw_data,
        base_cfg,
        strategy_name="V2.3 기본",
    )

    print("\n=== 기본 백테스트 결과 ===")
    if summary:
        for key, value in summary.items():
            print(f"{key}: {value}")

    output_dir = PROJECT_ROOT / "backtest_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    trades.to_csv(output_dir / "trades.csv", index=False, encoding="utf-8-sig")
    equity.to_csv(output_dir / "equity_curve.csv", index=False, encoding="utf-8-sig")

    print("\n=== 파라미터 / 슬리피지 비교 ===")
    comparison = compare_parameters(
        raw_data,
        base_cfg,
        param_grid,
        slippage_scenarios=[0.0005, 0.0010, 0.0015],
    )
    if not comparison.empty:
        print(comparison.to_string(index=False))
        comparison.to_csv(
            output_dir / "parameter_comparison.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print(f"\n결과 저장 위치: {output_dir}")
