from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Backtester V2.5 (5분봉 전용)
# - V2.4의 진입 조건 및 TP/SL 파라미터 유지
# - 거래당 위험금액 산정식 보정 (실제 매수 체결가 기준)
# - 24시간 거래대금: 최근 288개 5분봉이 연속된 경우에만 산출
# - 정책 B: 날짜 변경/종목 데이터 공백 중 pending 강제청산 유지
# - 정책 B 강제청산 대기 중 신규 진입 차단
# - BTC 미래 참조 방지, 시가/봉 내부 이벤트 분리
# - 수수료·슬리피지 분리 및 손익 산식 검증
# - MFE/MAE는 5분봉 전체 가격 범위 기준 추정치
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
BTC_TICKER = "KRW-BTC"
ALLOWED_INTERVAL = "minute5"
BAR_INTERVAL = pd.Timedelta(minutes=5)


@dataclass
class BacktestConfig:
    initial_capital: float = 500_000.0

    # Universe / signal (V2.3 동일)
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
    btc_drop_limit_pct: float = -1.0
    btc_ticker: str = BTC_TICKER

    # Position / risk
    max_positions: int = 2
    risk_per_trade_pct: float = 0.005
    daily_loss_limit_pct: float = -0.01
    daily_stop_policy: str = "A"  # A: 신규중단, B: 시가강제청산, C: 사전계획위험차단
    max_position_pct: float = 0.50
    max_hold_bars: int = 12
    min_order_krw: float = 5_000.0

    # Exit strategy (V2.3 동일)
    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.0

    # Costs: each side
    fee_rate: float = 0.0005
    slippage_rate: float = 0.0005

    # Data handling
    min_history_bars: int = 30
    max_entry_delay_minutes: int = 5


def _cfg_dict(cfg: BacktestConfig | dict[str, Any]) -> dict[str, Any]:
    return asdict(cfg) if isinstance(cfg, BacktestConfig) else dict(cfg)


def _validate_config(cfg: dict[str, Any]) -> None:
    if float(cfg.get("initial_capital", 0)) <= 0:
        raise ValueError("initial_capital은 0보다 커야 합니다.")
    for key in ("top_volume_limit", "vol_window", "atr_period", "value_window",
                "max_positions", "max_hold_bars", "min_history_bars"):
        if int(cfg.get(key, 0)) <= 0:
            raise ValueError(f"{key}은 1 이상이어야 합니다.")
    for key in ("fee_rate", "slippage_rate"):
        if not 0.0 <= float(cfg.get(key, -1)) < 1.0:
            raise ValueError(f"{key}는 0 이상 1 미만이어야 합니다.")
    if not 0.0 < float(cfg.get("risk_per_trade_pct", 0)) <= 1.0:
        raise ValueError("risk_per_trade_pct는 0 초과 1 이하이어야 합니다.")
    if not 0.0 < float(cfg.get("max_position_pct", 0)) <= 1.0:
        raise ValueError("max_position_pct는 0 초과 1 이하이어야 합니다.")
    if float(cfg.get("daily_loss_limit_pct", 0)) >= 0:
        raise ValueError("daily_loss_limit_pct는 음수여야 합니다 (예: -0.01).")
    if float(cfg.get("min_price", 0)) < 0:
        raise ValueError("min_price는 0 이상이어야 합니다.")
    if float(cfg.get("tp_atr_mult", 0)) <= 0 or float(cfg.get("sl_atr_mult", 0)) <= 0:
        raise ValueError("TP/SL ATR 배수는 0보다 커야 합니다.")
    if str(cfg.get("daily_stop_policy", "")).upper() not in {"A", "B", "C"}:
        raise ValueError("daily_stop_policy는 'A', 'B', 'C' 중 하나여야 합니다.")
    if int(cfg.get("max_entry_delay_minutes", 0)) <= 0:
        raise ValueError("max_entry_delay_minutes는 1 이상이어야 합니다.")


def _to_kst_index(index: pd.Index) -> pd.DatetimeIndex:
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
        out["value"] = out["value"].fillna(out["close"] * out["volume"])

    valid = (
        out[required].notna().all(axis=1)
        & (out[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (out["volume"] >= 0)
        & (out["value"] >= 0)
        & (out["high"] >= out["low"])
        & (out["high"] >= out[["open", "close"]].max(axis=1))
        & (out["low"] <= out[["open", "close"]].min(axis=1))
    )
    cleaned = out.loc[valid].copy()

    if cleaned.empty:
        return cleaned

    gaps = cleaned.index.to_series().diff()
    gap_count = int((gaps > BAR_INTERVAL).sum())
    if gap_count:
        print(f"[데이터 경고] {ticker}: 5분봉 시간 공백 {gap_count}구간 감지")
    return cleaned


# =============================================================================
# 1. Data loading and indicators
# =============================================================================

def load_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    tickers: list[str] | None = None,
    interval: str = ALLOWED_INTERVAL,
    min_history_bars: int = 30,
) -> dict[str, pd.DataFrame]:
    if interval != ALLOWED_INTERVAL:
        raise ValueError(f"V2.5는 '{ALLOWED_INTERVAL}' 전용입니다. 입력값: {interval}")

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


def _consecutive_window_sum(
    values: pd.Series,
    index: pd.DatetimeIndex,
    window: int,
) -> pd.Series:
    """
    최근 window개 캔들이 모두 정확히 5분 간격으로 연속된 경우에만 합계를 반환.
    288개 기준으로 약 24시간(첫 캔들~마지막 캔들 간격 23시간 55분)의
    거래대금을 계산한다. 결측 구간이 있으면 해당 시점의 값은 NaN 처리한다.
    """
    rolling_sum = values.rolling(window=window, min_periods=window).sum()
    time_diff = pd.Series(index, index=index).diff()
    is_contiguous = time_diff.eq(BAR_INTERVAL)
    # 연속 구간의 길이를 계산한다. 첫 행은 새로운 구간의 시작이다.
    run_id = (~is_contiguous).cumsum()
    run_length = run_id.groupby(run_id).cumcount() + 1
    return rolling_sum.where(run_length >= window)


def calculate_indicators(
    df: pd.DataFrame,
    vol_window: int = 20,
    atr_period: int = 14,
    value_window: int = 288,
) -> pd.DataFrame:
    data = df.copy()
    data.index = _to_kst_index(data.index)
    data = data.sort_index()

    data["avg_vol"] = data["volume"].shift(1).rolling(
        window=vol_window, min_periods=vol_window
    ).mean()
    data["vol_ratio"] = np.where(
        data["avg_vol"] > 0, data["volume"] / data["avg_vol"], np.nan
    )

    candle_range = data["high"] - data["low"]
    body = data["close"] - data["open"]
    upper_wick = data["high"] - data[["open", "close"]].max(axis=1)

    data["is_bullish"] = data["close"] > data["open"]
    data["body_ratio"] = np.where(candle_range > 0, body.abs() / candle_range, 0.0)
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
    data["atr"] = true_range.rolling(
        window=atr_period, min_periods=atr_period
    ).mean()

    data["rolling_value_288"] = _consecutive_window_sum(
        data["value"].astype(float), data.index, value_window
    )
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
# 2. BTC market context and signal generation
# =============================================================================

def _latest_row_at_or_before(
    df: pd.DataFrame, timestamp: pd.Timestamp
) -> pd.Series | None:
    pos = df.index.searchsorted(timestamp, side="right") - 1
    if pos < 0:
        return None
    return df.iloc[pos]


def get_btc_returns(
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
    strictly_before: bool = False,
) -> tuple[float | None, float | None]:
    btc_ticker = str(cfg.get("btc_ticker", BTC_TICKER))
    if btc_ticker not in ind_map:
        return None, None
    btc = ind_map[btc_ticker]
    side = "left" if strictly_before else "right"
    pos = btc.index.searchsorted(timestamp, side=side) - 1
    if pos < 3:
        return None, None

    latest_close = float(btc.iloc[pos]["close"])
    close_5m_ago = float(btc.iloc[pos - 1]["close"])
    close_15m_ago = float(btc.iloc[pos - 3]["close"])
    if min(latest_close, close_5m_ago, close_15m_ago) <= 0:
        return None, None
    return (
        (latest_close / close_5m_ago - 1.0) * 100.0,
        (latest_close / close_15m_ago - 1.0) * 100.0,
    )


def is_btc_market_safe(
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
    strictly_before: bool = False,
) -> bool:
    if not cfg.get("btc_filter_enabled", True):
        return True
    ret_5m, ret_15m = get_btc_returns(
        ind_map, timestamp, cfg, strictly_before=strictly_before
    )
    if ret_5m is None or ret_15m is None:
        return False
    limit = float(cfg.get("btc_drop_limit_pct", -1.0))
    return ret_5m > limit and ret_15m > limit


def generate_signals(
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    if not is_btc_market_safe(ind_map, timestamp, cfg, strictly_before=False):
        return []

    sig_btc_5m, sig_btc_15m = get_btc_returns(
        ind_map, timestamp, cfg, strictly_before=False
    )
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
        atr, vol_ratio = row["atr"], row["vol_ratio"]
        if pd.isna(atr) or float(atr) <= 0 or pd.isna(vol_ratio):
            continue
        if (
            bool(row["is_bullish"])
            and float(vol_ratio) >= vol_mult
            and float(row["body_ratio"]) >= min_body
            and float(row["upper_wick_ratio"]) <= max_wick
        ):
            signals.append({
                "ticker": ticker,
                "signal_time": timestamp,
                "vol_ratio": float(vol_ratio),
                "body_ratio": float(row["body_ratio"]),
                "upper_wick_ratio": float(row["upper_wick_ratio"]),
                "val_288": value_288,
                "atr": float(atr),
                "signal_btc_ret_5m": sig_btc_5m,
                "signal_btc_ret_15m": sig_btc_15m,
            })

    signals.sort(key=lambda x: (-x["vol_ratio"], -x["val_288"], x["ticker"]))
    return signals


def build_entry_schedule(
    ind_map: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> dict[pd.Timestamp, list[dict[str, Any]]]:
    schedule: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    all_times = sorted(set().union(*(df.index for df in ind_map.values())))

    for signal_time in all_times:
        for signal in generate_signals(ind_map, signal_time, cfg):
            ticker = signal["ticker"]
            ticker_index = ind_map[ticker].index
            next_pos = ticker_index.searchsorted(signal_time, side="right")
            if next_pos >= len(ticker_index):
                continue
            entry_time = ticker_index[next_pos]
            delay = (entry_time - signal_time).total_seconds() / 60.0
            if delay <= 0 or delay > int(cfg.get("max_entry_delay_minutes", 5)):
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
    signal_meta: dict[str, Any] | None = None,
    entry_btc_ret_5m: float | None = None,
    entry_btc_ret_15m: float | None = None,
) -> tuple[dict[str, Any] | None, float]:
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

    stop_sell_fill = sl_trigger * (1.0 - slip)
    entry_cost_per_unit = buy_fill * (1.0 + fee)
    stop_proceeds_per_unit = stop_sell_fill * (1.0 - fee)
    loss_per_unit = entry_cost_per_unit - stop_proceeds_per_unit
    if loss_per_unit <= 0 or buy_fill <= 0:
        return None, cash

    risk_budget = equity * risk_pct

    # 수정 핵심: qty = notional / buy_fill 이므로 위험한도도 buy_fill 기준으로 환산한다.
    # 그러면 qty * loss_per_unit <= risk_budget가 성립한다.
    risk_limited_notional = risk_budget * buy_fill / loss_per_unit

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
    buy_fee = notional * fee
    buy_slip_cost = qty * (buy_fill - open_price)
    total_cost = notional + buy_fee
    if total_cost > cash + 1e-8:
        return None, cash

    planned_stop_loss_krw = qty * loss_per_unit
    # 부동소수점 오차를 제외하고 위험예산 초과 여부를 방어적으로 확인한다.
    if planned_stop_loss_krw > risk_budget + 1e-6:
        raise ArithmeticError("계획 손절 위험액이 거래당 위험예산을 초과했습니다.")

    meta = signal_meta or {}
    position = {
        "ticker": ticker,
        "signal_time": meta.get("signal_time"),
        "entry_time": entry_time,
        "raw_entry_price": open_price,
        "entry_price": buy_fill,
        "qty": qty,
        "buy_fee": buy_fee,
        "buy_slip_cost": buy_slip_cost,
        "total_cost": total_cost,
        "tp_price": tp_trigger,
        "sl_price": sl_trigger,
        "planned_stop_loss_krw": planned_stop_loss_krw,
        "risk_budget_krw": risk_budget,
        "hold_bars": 0,
        "pending_liquidation": False,
        "entry_atr": atr,
        "entry_atr_pct": (atr / open_price) * 100.0,
        "entry_vol_ratio": meta.get("vol_ratio"),
        "entry_body_ratio": meta.get("body_ratio"),
        "entry_upper_wick": meta.get("upper_wick_ratio"),
        "signal_btc_ret_5m": meta.get("signal_btc_ret_5m"),
        "signal_btc_ret_15m": meta.get("signal_btc_ret_15m"),
        "entry_btc_ret_5m": entry_btc_ret_5m,
        "entry_btc_ret_15m": entry_btc_ret_15m,
        "max_high": open_price,
        "min_low": open_price,
        "ret_bar1_pct": np.nan,
        "ret_bar2_pct": np.nan,
    }
    return position, cash - total_cost


def _update_price_path(
    pos: dict[str, Any],
    bar: pd.Series,
    open_only: bool = False,
) -> None:
    o = float(bar["open"])
    if open_only:
        pos["max_high"] = max(pos["max_high"], o)
        pos["min_low"] = min(pos["min_low"], o)
        return

    h, low, c = float(bar["high"]), float(bar["low"]), float(bar["close"])
    pos["max_high"] = max(pos["max_high"], h)
    pos["min_low"] = min(pos["min_low"], low)
    raw_entry = float(pos["raw_entry_price"])
    ret_close_pct = (c / raw_entry - 1.0) * 100.0
    if pos["hold_bars"] == 1:
        pos["ret_bar1_pct"] = ret_close_pct
    elif pos["hold_bars"] == 2:
        pos["ret_bar2_pct"] = ret_close_pct


def _finalize_exit(
    pos: dict[str, Any],
    raw_exit: float,
    reason: str,
    bar_time: pd.Timestamp,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    fee = float(cfg.get("fee_rate", 0.0005))
    slip = float(cfg.get("slippage_rate", 0.0005))

    sell_fill = raw_exit * (1.0 - slip)
    sell_notional = pos["qty"] * sell_fill
    sell_fee = sell_notional * fee
    sell_slip_cost = pos["qty"] * (raw_exit - sell_fill)
    proceeds = sell_notional - sell_fee

    gross_pnl = pos["qty"] * (raw_exit - pos["raw_entry_price"])
    total_friction = (
        pos["buy_fee"] + sell_fee + pos["buy_slip_cost"] + sell_slip_cost
    )
    net_pnl = proceeds - pos["total_cost"]
    net_return = (net_pnl / pos["total_cost"]) * 100.0
    calculated_net_pnl = gross_pnl - total_friction
    if not np.isclose(net_pnl, calculated_net_pnl, rtol=1e-8, atol=0.01):
        raise ArithmeticError(
            f"{pos['ticker']} 손익 계산 불일치: "
            f"net_pnl={net_pnl:.4f}, gross-friction={calculated_net_pnl:.4f}"
        )

    raw_entry = float(pos["raw_entry_price"])
    mfe_pct = (pos["max_high"] / raw_entry - 1.0) * 100.0
    mae_pct = (pos["min_low"] / raw_entry - 1.0) * 100.0

    record = {
        "ticker": pos["ticker"],
        "signal_time": pos["signal_time"],
        "entry_time": pos["entry_time"],
        "exit_time": bar_time,
        "hold_bars": pos["hold_bars"],
        "raw_entry_price": round(pos["raw_entry_price"], 8),
        "entry_price": round(pos["entry_price"], 8),
        "raw_exit_price": round(raw_exit, 8),
        "exit_price": round(sell_fill, 8),
        "tp_price": round(pos["tp_price"], 8),
        "sl_price": round(pos["sl_price"], 8),
        "qty": round(pos["qty"], 10),
        "total_cost": round(pos["total_cost"], 2),
        "proceeds": round(proceeds, 2),
        "gross_pnl": round(gross_pnl, 2),
        "buy_fee": round(pos["buy_fee"], 2),
        "sell_fee": round(sell_fee, 2),
        "buy_slip_cost": round(pos["buy_slip_cost"], 2),
        "sell_slip_cost": round(sell_slip_cost, 2),
        "total_friction": round(total_friction, 2),
        "net_pnl": round(net_pnl, 2),
        "net_ret_pct": round(net_return, 4),
        "reason": reason,
        "entry_atr": round(pos["entry_atr"], 6),
        "entry_atr_pct": round(pos["entry_atr_pct"], 4),
        "planned_stop_loss_krw": round(pos["planned_stop_loss_krw"], 2),
        "risk_budget_krw": round(pos["risk_budget_krw"], 2),
        "entry_vol_ratio": round(pos["entry_vol_ratio"], 3) if pos["entry_vol_ratio"] is not None else np.nan,
        "entry_body_ratio": round(pos["entry_body_ratio"], 3) if pos["entry_body_ratio"] is not None else np.nan,
        "entry_upper_wick": round(pos["entry_upper_wick"], 3) if pos["entry_upper_wick"] is not None else np.nan,
        "signal_btc_ret_5m": round(pos["signal_btc_ret_5m"], 4) if pos["signal_btc_ret_5m"] is not None else np.nan,
        "signal_btc_ret_15m": round(pos["signal_btc_ret_15m"], 4) if pos["signal_btc_ret_15m"] is not None else np.nan,
        "entry_btc_ret_5m": round(pos["entry_btc_ret_5m"], 4) if pos["entry_btc_ret_5m"] is not None else np.nan,
        "entry_btc_ret_15m": round(pos["entry_btc_ret_15m"], 4) if pos["entry_btc_ret_15m"] is not None else np.nan,
        "mfe_pct": round(mfe_pct, 4),
        "mae_pct": round(mae_pct, 4),
        "ret_bar1_pct": round(pos["ret_bar1_pct"], 4) if pd.notna(pos["ret_bar1_pct"]) else np.nan,
        "ret_bar2_pct": round(pos["ret_bar2_pct"], 4) if pd.notna(pos["ret_bar2_pct"]) else np.nan,
    }
    return record, proceeds


def simulate_open_exit(
    pos: dict[str, Any],
    bar: pd.Series,
    bar_time: pd.Timestamp,
    cfg: dict[str, Any],
    force_daily_stop: bool = False,
) -> tuple[bool, dict[str, Any] | None, float]:
    o = float(bar["open"])
    reason = None
    if force_daily_stop:
        reason = "DAILY_STOP_FORCE_CLOSE"
    elif o <= pos["sl_price"]:
        reason = "SL"
    elif o >= pos["tp_price"]:
        reason = "TP"
    if reason is None:
        return False, None, 0.0
    _update_price_path(pos, bar, open_only=True)
    record, proceeds = _finalize_exit(pos, o, reason, bar_time, cfg)
    return True, record, proceeds


def simulate_intrabar_exit(
    pos: dict[str, Any],
    bar: pd.Series,
    bar_time: pd.Timestamp,
    cfg: dict[str, Any],
    force_end_of_test: bool = False,
) -> tuple[bool, dict[str, Any] | None, float]:
    _update_price_path(pos, bar, open_only=False)
    h, low, c = float(bar["high"]), float(bar["low"]), float(bar["close"])

    reason, raw_exit = None, None
    # 동일 5분봉에서 TP와 SL이 모두 닿으면 보수적으로 SL 우선 처리.
    if low <= pos["sl_price"]:
        reason, raw_exit = "SL", pos["sl_price"]
    elif h >= pos["tp_price"]:
        reason, raw_exit = "TP", pos["tp_price"]
    elif pos["hold_bars"] >= int(cfg.get("max_hold_bars", 12)):
        reason, raw_exit = "TIMEOUT", c
    elif force_end_of_test:
        reason, raw_exit = "END_OF_TEST", c

    if reason is None:
        return False, None, 0.0
    record, proceeds = _finalize_exit(pos, float(raw_exit), reason, bar_time, cfg)
    return True, record, proceeds


# =============================================================================
# 4. Equity, risk controls (A/B/C), and portfolio management
# =============================================================================

def _position_liquidation_value(
    pos: dict[str, Any],
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
    price_field: str = "close",
) -> float:
    fee = float(cfg.get("fee_rate", 0.0005))
    slip = float(cfg.get("slippage_rate", 0.0005))
    ticker_df = ind_map[pos["ticker"]]
    if timestamp in ticker_df.index:
        mark = float(ticker_df.loc[timestamp][price_field])
    else:
        row = _latest_row_at_or_before(ticker_df, timestamp)
        mark = pos["entry_price"] if row is None else float(row["close"])
    return pos["qty"] * mark * (1.0 - slip) * (1.0 - fee)


def calculate_equity(
    cash: float,
    positions: dict[str, dict[str, Any]],
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
    price_field: str = "close",
) -> float:
    return cash + sum(
        _position_liquidation_value(pos, ind_map, timestamp, cfg, price_field)
        for pos in positions.values()
    )


def _remaining_sl_risk_krw(
    pos: dict[str, Any],
    ind_map: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    cfg: dict[str, Any],
) -> float:
    cur_val = _position_liquidation_value(pos, ind_map, timestamp, cfg, "open")
    fee = float(cfg.get("fee_rate", 0.0005))
    slip = float(cfg.get("slippage_rate", 0.0005))
    sl_val = pos["qty"] * pos["sl_price"] * (1.0 - slip) * (1.0 - fee)
    return max(0.0, cur_val - sl_val)


def _activate_daily_stop(
    state: dict[str, Any],
    timestamp: pd.Timestamp,
    equity: float,
    daily_return: float,
    source: str,
    policy: str,
) -> None:
    state["daily_stop_active"] = True
    state["daily_stop_trigger_time"] = timestamp
    state["daily_stop_trigger_equity"] = equity
    state["daily_stop_trigger_return_pct"] = daily_return * 100.0
    state["daily_stop_trigger_source"] = source

    if policy == "B" and state["positions"]:
        state["pending_daily_liquidation"] = True
        for pos in state["positions"].values():
            pos["pending_liquidation"] = True


def manage_positions(
    timestamp: pd.Timestamp,
    scheduled_signals: list[dict[str, Any]],
    ind_map: dict[str, pd.DataFrame],
    last_bar_by_ticker: dict[str, pd.Timestamp],
    state: dict[str, Any],
    cfg: dict[str, Any],
    is_last_bar: bool = False,
) -> None:
    daily_limit = float(cfg.get("daily_loss_limit_pct", -0.01))
    policy = str(cfg.get("daily_stop_policy", "A")).upper()
    max_positions = int(cfg.get("max_positions", 2))
    bar_date = timestamp.tz_convert("Asia/Seoul").date()

    # 날짜 변경 시 당일 제한은 초기화하지만, 정책 B 청산 예약은 유지한다.
    if state["current_date"] != bar_date:
        state["current_date"] = bar_date
        state["daily_start_equity"] = state["last_equity"]
        state["daily_stop_active"] = False
        state["daily_stop_trigger_time"] = None
        state["daily_stop_trigger_equity"] = None
        state["daily_stop_trigger_return_pct"] = None
        state["daily_stop_trigger_source"] = None

    # 1) 시가 기준 일일 손실 제한 확인
    open_equity = calculate_equity(
        state["cash"], state["positions"], ind_map, timestamp, cfg, "open"
    )
    daily_return_open = (
        open_equity / state["daily_start_equity"] - 1.0
        if state["daily_start_equity"] > 0 else 0.0
    )
    if daily_return_open <= daily_limit and not state["daily_stop_active"]:
        _activate_daily_stop(
            state, timestamp, open_equity, daily_return_open, "OPEN", policy
        )

    # 2) 시가 단계: 기존 포지션 갭 SL/TP 및 정책 B 강제청산
    for ticker in list(state["positions"].keys()):
        if timestamp not in ind_map[ticker].index:
            continue
        pos = state["positions"][ticker]
        pos["hold_bars"] += 1
        bar = ind_map[ticker].loc[timestamp]
        should_force_close = (
            policy == "B"
            and (state["daily_stop_active"] or pos.get("pending_liquidation", False))
        )
        closed, record, proceeds = simulate_open_exit(
            pos, bar, timestamp, cfg, force_daily_stop=should_force_close
        )
        if closed and record is not None:
            state["cash"] += proceeds
            state["trades"].append(record)
            del state["positions"][ticker]

    # pending 포지션이 전부 정리된 경우에만 전역 예약 해제.
    state["pending_daily_liquidation"] = any(
        p.get("pending_liquidation", False) for p in state["positions"].values()
    )

    # 3) 시가 신규 진입. 정책 B의 미체결 강제청산 예약이 남아 있으면 진입 금지.
    entry_blocked = (
        state["daily_stop_active"]
        or (policy == "B" and state["pending_daily_liquidation"])
    )
    if not is_last_bar and not entry_blocked:
        entry_btc_5m, entry_btc_15m = get_btc_returns(
            ind_map, timestamp, cfg, strictly_before=True
        )
        btc_safe_at_entry = is_btc_market_safe(
            ind_map, timestamp, cfg, strictly_before=True
        )
        if btc_safe_at_entry:
            entry_cash_remaining = state["cash"]
            for signal in scheduled_signals:
                if len(state["positions"]) >= max_positions:
                    break
                ticker = signal["ticker"]
                if ticker in state["positions"] or timestamp not in ind_map[ticker].index:
                    continue
                if timestamp >= last_bar_by_ticker[ticker]:
                    continue

                available_cash = min(state["cash"], entry_cash_remaining)
                if available_cash <= 0:
                    break
                open_price = float(ind_map[ticker].loc[timestamp, "open"])
                current_equity = calculate_equity(
                    state["cash"], state["positions"], ind_map, timestamp, cfg, "open"
                )
                candidate_pos, cash_after = simulate_entry(
                    ticker=ticker,
                    entry_time=timestamp,
                    open_price=open_price,
                    atr=float(signal["atr"]),
                    equity=current_equity,
                    cash=available_cash,
                    cfg=cfg,
                    signal_meta=signal,
                    entry_btc_ret_5m=entry_btc_5m,
                    entry_btc_ret_15m=entry_btc_15m,
                )
                if candidate_pos is None:
                    continue

                # 정책 C: 기존 포지션 잔여 손절 위험 + 신규 계획 손절 위험.
                if policy == "C" and state["daily_start_equity"] > 0:
                    remaining_risk = sum(
                        _remaining_sl_risk_krw(p, ind_map, timestamp, cfg)
                        for p in state["positions"].values()
                    )
                    projected_equity = (
                        current_equity - remaining_risk
                        - candidate_pos["planned_stop_loss_krw"]
                    )
                    projected_daily_ret = (
                        projected_equity / state["daily_start_equity"] - 1.0
                    )
                    if projected_daily_ret <= daily_limit:
                        continue

                spent_cash = available_cash - cash_after
                state["cash"] -= spent_cash
                entry_cash_remaining -= spent_cash
                candidate_pos["hold_bars"] = 1
                state["positions"][ticker] = candidate_pos

    # 4) 봉 내부/종가 청산
    for ticker in list(state["positions"].keys()):
        if timestamp not in ind_map[ticker].index:
            continue
        pos = state["positions"][ticker]
        bar = ind_map[ticker].loc[timestamp]
        ticker_last = timestamp >= last_bar_by_ticker[ticker]
        closed, record, proceeds = simulate_intrabar_exit(
            pos, bar, timestamp, cfg,
            force_end_of_test=(is_last_bar or ticker_last),
        )
        if closed and record is not None:
            state["cash"] += proceeds
            state["trades"].append(record)
            del state["positions"][ticker]

    # 5) 종가 평가 및 손실 제한 확인
    close_equity = calculate_equity(
        state["cash"], state["positions"], ind_map, timestamp, cfg, "close"
    )
    state["last_equity"] = close_equity
    daily_return_close = (
        close_equity / state["daily_start_equity"] - 1.0
        if state["daily_start_equity"] > 0 else 0.0
    )
    if daily_return_close <= daily_limit and not state["daily_stop_active"]:
        _activate_daily_stop(
            state, timestamp, close_equity, daily_return_close, "CLOSE", policy
        )

    state["equity_records"].append({
        "timestamp": timestamp,
        "date": bar_date,
        "cash": round(state["cash"], 2),
        "equity": round(close_equity, 2),
        "open_positions": len(state["positions"]),
        "daily_return_open_pct": round(daily_return_open * 100.0, 4),
        "daily_return_close_pct": round(daily_return_close * 100.0, 4),
        "daily_stop_active": state["daily_stop_active"],
        "pending_daily_liquidation": state["pending_daily_liquidation"],
        "daily_stop_trigger_time": state["daily_stop_trigger_time"],
        "daily_stop_trigger_equity": (
            round(state["daily_stop_trigger_equity"], 2)
            if state["daily_stop_trigger_equity"] is not None else np.nan
        ),
        "daily_stop_trigger_return_pct": (
            round(state["daily_stop_trigger_return_pct"], 4)
            if state["daily_stop_trigger_return_pct"] is not None else np.nan
        ),
        "daily_stop_trigger_source": state["daily_stop_trigger_source"],
    })


# =============================================================================
# 5. Metrics and backtest runner
# =============================================================================

def calculate_metrics(
    trades_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    initial_capital: float,
    strategy_name: str = "V2.5",
    daily_limit_pct: float = -1.0,
) -> dict[str, Any]:
    if equity_df.empty:
        equity_values = pd.Series([initial_capital], dtype=float)
        breach_days, min_daily_ret, stop_activation_count = 0, 0.0, 0
    else:
        equity_values = pd.concat([
            pd.Series([initial_capital], dtype=float),
            equity_df["equity"].astype(float).reset_index(drop=True),
        ], ignore_index=True)
        daily_min = equity_df.groupby("date")["daily_return_close_pct"].min()
        breach_days = int((daily_min <= daily_limit_pct).sum())
        min_daily_ret = float(pd.concat([
            equity_df["daily_return_open_pct"],
            equity_df["daily_return_close_pct"],
        ]).min())
        stop_activation_count = int(
            equity_df.groupby("date")["daily_stop_active"].max().sum()
        )

    final_equity = float(equity_values.iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0
    peak = equity_values.cummax()
    mdd = float(((equity_values / peak - 1.0) * 100.0).min())
    base = {
        "전략": strategy_name,
        "거래수": int(len(trades_df)),
        "승률(%)": 0.0,
        "ProfitFactor": 0.0,
        "평균손익비": 0.0,
        "순손익(원)": round(final_equity - initial_capital, 2),
        "누적수익(%)": round(total_return_pct, 2),
        "MDD(%)": round(mdd, 2),
        "손실제한 발동일수": stop_activation_count,
        "일일 종가 한도초과일수": breach_days,
        "최저 관측 일일수익(%)": round(min_daily_ret, 4),
        "총비용(원)": 0.0,
        "평균MFE(%)": 0.0,
        "평균MAE(%)": 0.0,
    }
    if trades_df.empty:
        return base

    wins = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"]
    losses = trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"]
    gross_profit, gross_loss = float(wins.sum()), abs(float(losses.sum()))
    base["승률(%)"] = round(len(wins) / len(trades_df) * 100.0, 2)
    base["ProfitFactor"] = (
        round(gross_profit / gross_loss, 3) if gross_loss > 0
        else (float("inf") if gross_profit > 0 else 0.0)
    )
    avg_win = float(wins.mean()) if not wins.empty else 0.0
    avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
    base["평균손익비"] = (
        round(avg_win / avg_loss, 3) if avg_loss > 0
        else (float("inf") if avg_win > 0 else 0.0)
    )
    base["총비용(원)"] = round(float(trades_df["total_friction"].sum()), 2)
    base["평균MFE(%)"] = round(float(trades_df["mfe_pct"].mean()), 4)
    base["평균MAE(%)"] = round(float(trades_df["mae_pct"].mean()), 4)
    return base


def run_backtest(
    data_map: dict[str, pd.DataFrame],
    cfg: BacktestConfig | dict[str, Any] | None = None,
    strategy_name: str = "V2.5",
    prepared: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    if not data_map:
        return {}, pd.DataFrame(), pd.DataFrame()
    cfg_dict = _cfg_dict(cfg or BacktestConfig())
    _validate_config(cfg_dict)
    ind_map = data_map if prepared else prepare_data(data_map, cfg_dict)
    all_timestamps = sorted(set().union(*(df.index for df in ind_map.values())))
    if not all_timestamps:
        return {}, pd.DataFrame(), pd.DataFrame()

    last_bar_by_ticker = {
        t: df.index[-1] for t, df in ind_map.items() if not df.empty
    }
    entry_schedule = build_entry_schedule(ind_map, cfg_dict)
    initial = float(cfg_dict.get("initial_capital", 500_000.0))
    state: dict[str, Any] = {
        "cash": initial,
        "last_equity": initial,
        "current_date": None,
        "daily_start_equity": initial,
        "daily_stop_active": False,
        "pending_daily_liquidation": False,
        "daily_stop_trigger_time": None,
        "daily_stop_trigger_equity": None,
        "daily_stop_trigger_return_pct": None,
        "daily_stop_trigger_source": None,
        "positions": {},
        "trades": [],
        "equity_records": [],
    }

    for idx, timestamp in enumerate(all_timestamps):
        manage_positions(
            timestamp, entry_schedule.get(timestamp, []), ind_map,
            last_bar_by_ticker, state, cfg_dict,
            is_last_bar=(idx == len(all_timestamps) - 1),
        )

    trades_df = pd.DataFrame(state["trades"])
    equity_df = pd.DataFrame(state["equity_records"])
    summary = calculate_metrics(
        trades_df, equity_df, initial,
        strategy_name=strategy_name,
        daily_limit_pct=float(cfg_dict.get("daily_loss_limit_pct", -0.01)) * 100.0,
    )
    return summary, trades_df, equity_df


def compare_daily_stop_policies(
    data_map: dict[str, pd.DataFrame],
    base_cfg: BacktestConfig | dict[str, Any],
) -> pd.DataFrame:
    base = _cfg_dict(base_cfg)
    prepared_map = prepare_data(data_map, base)
    labels = {
        "A": "정책 A (신규 진입만 중단)",
        "B": "정책 B (시가 강제청산)",
        "C": "정책 C (사전 계획위험 차단)",
    }
    rows = []
    for code, label in labels.items():
        cfg = {**base, "daily_stop_policy": code}
        summary, _, _ = run_backtest(
            prepared_map, cfg, strategy_name=label, prepared=True
        )
        if summary:
            rows.append(summary)
    return pd.DataFrame(rows)


# =============================================================================
# 6. Lightweight internal checks
# =============================================================================

def run_internal_checks() -> None:
    """핵심 수정사항의 간단한 자체 검증. 실제 시장 성과 검증을 대체하지 않는다."""
    idx = pd.date_range(
        "2026-01-01 00:00", periods=300, freq="5min", tz="Asia/Seoul"
    )
    values = pd.Series(1.0, index=idx)
    continuous = _consecutive_window_sum(values, idx, 288)
    assert pd.isna(continuous.iloc[286])
    assert continuous.iloc[287] == 288.0

    # 중간 봉 하나를 제거하면 연속 288개가 다시 쌓이기 전까지 NaN이어야 한다.
    gap_idx = idx.delete(150)
    gap_values = pd.Series(1.0, index=gap_idx)
    gap_result = _consecutive_window_sum(gap_values, gap_idx, 288)
    assert pd.isna(gap_result.loc[gap_idx[150]])
    assert gap_result.notna().sum() == 0

    cfg = asdict(BacktestConfig())
    t = pd.Timestamp("2026-01-01 00:00", tz="Asia/Seoul")
    pos, _ = simulate_entry(
        ticker="KRW-TEST", entry_time=t, open_price=10_000.0,
        atr=100.0, equity=500_000.0, cash=500_000.0, cfg=cfg,
    )
    assert pos is not None
    assert pos["planned_stop_loss_krw"] <= pos["risk_budget_krw"] + 1e-6
    print("[자체검증] 연속 288봉 거래대금 / 결측 구간 / 거래당 위험예산: 통과")


if __name__ == "__main__":
    config = BacktestConfig()
    _validate_config(asdict(config))
    run_internal_checks()

    raw_data = load_data(
        DEFAULT_DATA_DIR,
        interval=ALLOWED_INTERVAL,
        min_history_bars=config.min_history_bars,
    )
    if not raw_data:
        print("[중단] 로드된 캔들 데이터가 없습니다.")
        raise SystemExit(1)

    print(f"=== V2.5 (5분봉 전용) 로드 종목: {len(raw_data)}개 ===")
    print("※ 24시간 거래대금은 최근 288개 연속 5분봉이 있을 때만 계산합니다.")
    print("※ OHLCV 기반이므로 실시간 호가 스프레드 0.30% 필터는 미적용입니다.")
    print("※ MFE/MAE는 5분봉 전체 가격 범위 기준 추정치입니다.\n")

    base_cfg = asdict(config)
    summary, trades, equity = run_backtest(
        raw_data, base_cfg, strategy_name="V2.5 기본 (정책 A)"
    )

    print("=== 기본 백테스트 결과 ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    output_dir = PROJECT_ROOT / "backtest_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    trades.to_csv(output_dir / "trades_v25.csv", index=False, encoding="utf-8-sig")
    equity.to_csv(
        output_dir / "equity_curve_v25.csv", index=False, encoding="utf-8-sig"
    )

    print("\n=== 일일 손실 제한 정책(A/B/C) 비교 ===")
    policy_df = compare_daily_stop_policies(raw_data, base_cfg)
    print(policy_df.to_string(index=False))
    policy_df.to_csv(
        output_dir / "daily_stop_comparison_v25.csv",
        index=False, encoding="utf-8-sig",
    )
    print(f"\n결과 저장 위치: {output_dir}")
