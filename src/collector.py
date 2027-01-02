from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pyupbit
import requests

# 프로젝트 루트 기준 data 폴더 경로 고정
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_REPORT_DIR = DEFAULT_DATA_DIR / "reports"

KST_TZ = ZoneInfo("Asia/Seoul")
UTC_TZ = ZoneInfo("UTC")
BTC_TICKER = "KRW-BTC"
REQUIRED_OHLCV_COLS = ["open", "high", "low", "close", "volume"]
OUTPUT_COLS = ["open", "high", "low", "close", "volume", "value"]

INTERVAL_TO_MINUTES = {
    "minute1": 1,
    "minute3": 3,
    "minute5": 5,
    "minute10": 10,
    "minute15": 15,
    "minute30": 30,
    "minute60": 60,
    "minute240": 240,
}

INTERVAL_TO_FREQ = {
    "minute1": "1min",
    "minute3": "3min",
    "minute5": "5min",
    "minute10": "10min",
    "minute15": "15min",
    "minute30": "30min",
    "minute60": "60min",
    "minute240": "240min",
    "day": "1D",
}


def _bar_delta(interval: str) -> pd.Timedelta:
    if interval == "day":
        return pd.Timedelta(days=1)
    if interval in INTERVAL_TO_MINUTES:
        return pd.Timedelta(minutes=INTERVAL_TO_MINUTES[interval])
    raise ValueError(f"지원하지 않는 interval입니다: {interval}")


def _to_kst_index(index: pd.Index) -> pd.DatetimeIndex:
    """인덱스를 Asia/Seoul 타임존으로 통일합니다 (naive는 KST로 간주)."""
    parsed = pd.to_datetime(index, errors="coerce")
    idx = pd.DatetimeIndex(parsed)
    if idx.tz is None:
        return idx.tz_localize(KST_TZ)
    return idx.tz_convert(KST_TZ)


def _to_kst_timestamp(ts: pd.Timestamp | str) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize(KST_TZ)
    return t.tz_convert(KST_TZ)


def _format_upbit_to_utc(ts: pd.Timestamp) -> str:
    """KST 타임스탬프를 업비트 API `to` 파라미터용 UTC 문자열로 변환합니다."""
    kst_ts = _to_kst_timestamp(ts)
    return kst_ts.tz_convert(UTC_TZ).strftime("%Y-%m-%d %H:%M:%S")


def resolve_collection_window(
    interval: str = "minute5",
    eval_days: int = 90,
    warmup_days: int = 2,
    end_date: str = "auto",
) -> dict[str, pd.Timestamp]:
    """
    워밍업 + 평가(개발 60일 / 검증 30일 등) 날짜 구간을 KST 기준으로 계산합니다.
    - end_date='auto': 오늘 직전 마감일(어제 마지막 완전 봉) 기준
    - end_date='YYYY-MM-DD': 해당 날짜의 마지막 완전 봉까지 포함
    """
    if eval_days <= 0:
        raise ValueError("eval_days는 1 이상이어야 합니다.")
    if warmup_days < 0:
        raise ValueError("warmup_days는 0 이상이어야 합니다.")

    delta = _bar_delta(interval)
    if end_date.lower() == "auto":
        now_kst = pd.Timestamp(datetime.now(KST_TZ))
        target_day = now_kst.normalize() - pd.Timedelta(days=1)
    else:
        parsed_day = pd.Timestamp(end_date)
        if parsed_day.tzinfo is None:
            target_day = parsed_day.tz_localize(KST_TZ).normalize()
        else:
            target_day = parsed_day.tz_convert(KST_TZ).normalize()

    if interval == "day":
        end_ts = target_day
        eval_start_ts = target_day - pd.Timedelta(days=eval_days - 1)
        start_ts = eval_start_ts - pd.Timedelta(days=warmup_days)
        dev_days = max(1, (eval_days * 2) // 3)
        dev_end_ts = eval_start_ts + pd.Timedelta(days=dev_days - 1)
        val_start_ts = dev_end_ts + pd.Timedelta(days=1)
    else:
        end_ts = target_day + pd.Timedelta(days=1) - delta
        eval_start_ts = target_day - pd.Timedelta(days=eval_days - 1)
        start_ts = eval_start_ts - pd.Timedelta(days=warmup_days)
        dev_days = max(1, (eval_days * 2) // 3)
        dev_end_ts = eval_start_ts + pd.Timedelta(days=dev_days) - delta
        val_start_ts = dev_end_ts + delta

    return {
        "start_ts": start_ts,
        "eval_start_ts": eval_start_ts,
        "dev_end_ts": dev_end_ts,
        "val_start_ts": val_start_ts,
        "end_ts": end_ts,
    }


def _grid_aligned_mask(idx: pd.DatetimeIndex, interval: str) -> pd.Series:
    """분봉(1~60분)의 시작 시각 그리드 정렬을 확인합니다."""
    if len(idx) == 0:
        return pd.Series(dtype=bool)
    if interval == "day":
        # 업비트 일봉은 KST 자정이 아닌 09:00 경계일 수 있으므로
        # 여기서는 시·분 경계를 임의로 고정하지 않습니다.
        ok = (idx.minute == 0) & (idx.second == 0) & (idx.microsecond == 0)
        return pd.Series(ok, index=idx)
    if interval in INTERVAL_TO_MINUTES and INTERVAL_TO_MINUTES[interval] <= 60:
        step = INTERVAL_TO_MINUTES[interval]
        minutes_of_day = idx.hour * 60 + idx.minute
        ok = (
            (minutes_of_day % step == 0)
            & (idx.second == 0)
            & (idx.microsecond == 0)
        )
        return pd.Series(ok, index=idx)
    # 4시간봉 등은 KST 일중 단순 modulo만으로 거래소 경계를 단정하지 않습니다.
    return pd.Series(True, index=idx)
def clean_ohlcv(
    df: pd.DataFrame | None,
    interval: str = "minute5",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    OHLCV 데이터를 KST 정렬·중복 제거·품질 필터링합니다.
    - 이상치/결측 행을 임의로 보간하거나 채우지 않고 제거 후 건수를 기록합니다.
    """
    stats = {
        "raw_rows": 0,
        "bad_timestamp_rows": 0,
        "duplicates_removed": 0,
        "value_filled_rows": 0,
        "invalid_ohlcv_rows": 0,
        "off_grid_rows": 0,
        "clean_rows": 0,
    }
    if df is None or df.empty:
        return pd.DataFrame(columns=OUTPUT_COLS), stats

    missing_cols = [c for c in REQUIRED_OHLCV_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"필수 컬럼 누락: {missing_cols}")

    out = df.copy()
    stats["raw_rows"] = int(len(out))

    idx = _to_kst_index(out.index)
    valid_ts = ~idx.isna()
    stats["bad_timestamp_rows"] = int((~valid_ts).sum())
    if stats["bad_timestamp_rows"] > 0:
        out = out.loc[valid_ts].copy()
        idx = idx[valid_ts]

    out.index = idx
    out.index.name = "timestamp"

    dup_mask = out.index.duplicated(keep="last")
    stats["duplicates_removed"] = int(dup_mask.sum())
    if stats["duplicates_removed"] > 0:
        out = out.loc[~dup_mask].copy()
    out.sort_index(inplace=True)

    for col in REQUIRED_OHLCV_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if "value" in out.columns:
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        fill_mask = out["value"].isna() & out["close"].notna() & out["volume"].notna()
        stats["value_filled_rows"] = int(fill_mask.sum())
        if stats["value_filled_rows"] > 0:
            out.loc[fill_mask, "value"] = (
                out.loc[fill_mask, "close"] * out.loc[fill_mask, "volume"]
            )
    else:
        out["value"] = out["close"] * out["volume"]
        stats["value_filled_rows"] = int(
            (out["close"].notna() & out["volume"].notna()).sum()
        )

    numeric = out[OUTPUT_COLS]
    finite_values = pd.Series(
        __import__("numpy").isfinite(numeric.to_numpy(dtype=float)).all(axis=1),
        index=out.index,
    )
    valid_ohlcv = (
        numeric.notna().all(axis=1)
        & finite_values
        & (out[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (out["volume"] >= 0)
        & (out["value"] >= 0)
        & (out["high"] >= out["low"])
        & (out["high"] >= out[["open", "close"]].max(axis=1))
        & (out["low"] <= out[["open", "close"]].min(axis=1))
    )
    stats["invalid_ohlcv_rows"] = int((~valid_ohlcv).sum())
    out = out.loc[valid_ohlcv, OUTPUT_COLS].copy()

    if not out.empty:
        grid_ok = _grid_aligned_mask(out.index, interval)
        stats["off_grid_rows"] = int((~grid_ok).sum())
        if stats["off_grid_rows"] > 0:
            out = out.loc[grid_ok].copy()

    stats["clean_rows"] = int(len(out))
    return out, stats


def resample_complete_bars(
    df: pd.DataFrame,
    target_minutes: int,
    base_minutes: int = 5,
) -> pd.DataFrame:
    """
    하위 분봉을 상위 분봉으로 리샘플링합니다.
    같은 구간에 행 개수만 충분한 것이 아니라, 정확한 base-minute timestamp가
    모두 존재할 때만 상위 봉을 완전봉으로 인정합니다.
    """
    if target_minutes <= base_minutes or target_minutes % base_minutes != 0:
        raise ValueError(
            f"target_minutes({target_minutes})는 base_minutes({base_minutes})의 배수여야 합니다."
        )
    if df is None or df.empty:
        return pd.DataFrame(columns=OUTPUT_COLS)

    required_count = target_minutes // base_minutes
    work = df.copy()
    work.index = _to_kst_index(work.index)
    work = work[~work.index.duplicated(keep="last")].sort_index()
    work = work.loc[_grid_aligned_mask(work.index, f"minute{base_minutes}")]

    if work.empty:
        return pd.DataFrame(columns=OUTPUT_COLS)

    rule = f"{target_minutes}min"
    resampler = work.resample(rule, label="left", closed="left")
    counts = resampler["close"].count()
    agg = resampler.agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "value": "sum",
        }
    )

    # base grid에 정렬된 중복 없는 봉이 required_count개면 해당 bucket의
    # 모든 구성 timestamp가 존재하는 경우에만 통과합니다.
    complete_idx = counts.index[counts == required_count]
    complete = agg.loc[complete_idx].copy()
    complete.index.name = "timestamp"
    return complete

def _compute_gaps(
    unique_idx: pd.DatetimeIndex,
    delta: pd.Timedelta,
    top_n: int = 5,
) -> tuple[int, int, float, list[dict[str, Any]]]:
    if len(unique_idx) < 2:
        return 0, 0, 0.0, []

    diffs = unique_idx.to_series().diff()
    gap_positions = diffs[diffs > delta]
    if gap_positions.empty:
        return 0, 0, 0.0, []

    gaps: list[dict[str, Any]] = []
    for cur_ts, diff in gap_positions.items():
        prev_ts = cur_ts - diff
        missing_bars = int(round(diff / delta)) - 1
        if missing_bars <= 0:
            continue
        gaps.append(
            {
                "gap_start": str(prev_ts + delta),
                "gap_end": str(cur_ts - delta),
                "missing_bars": missing_bars,
                "missing_minutes": round(
                    missing_bars * (delta.total_seconds() / 60.0), 1
                ),
            }
        )

    gaps.sort(key=lambda g: g["missing_bars"], reverse=True)
    max_gap_bars = gaps[0]["missing_bars"] if gaps else 0
    max_gap_minutes = gaps[0]["missing_minutes"] if gaps else 0.0
    return len(gaps), max_gap_bars, max_gap_minutes, gaps[:top_n]


def validate_ohlcv(
    df: pd.DataFrame,
    interval: str = "minute5",
    start_ts: pd.Timestamp | None = None,
    end_ts: pd.Timestamp | None = None,
    eval_start_ts: pd.Timestamp | None = None,
    min_warmup_bars: int = 360,
    clean_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """
    수집·전처리된 캔들 데이터의 무결성, 결측 구간(중복 보정), 워밍업 및
    15분·30분 완전봉 생성 가능 비율을 검증합니다.
    """
    if df is None or df.empty:
        return {"valid": False, "reason": "빈 데이터", "count": 0}

    idx = _to_kst_index(df.index)
    dup_count = int(idx.duplicated().sum())
    unique_idx = idx[~idx.duplicated(keep="last")].sort_values()

    actual_start = unique_idx.min()
    actual_end = unique_idx.max()
    freq = INTERVAL_TO_FREQ.get(interval)
    delta = _bar_delta(interval)

    # 내부 구간 결측: 중복 제거 후 expected.difference(unique_idx)로 정확히 산출
    inner_expected = 0
    inner_missing = 0
    if freq and len(unique_idx) >= 2:
        expected_inner = pd.date_range(start=actual_start, end=actual_end, freq=freq)
        inner_expected = len(expected_inner)
        inner_missing = len(expected_inner.difference(unique_idx))
    elif freq:
        inner_expected = len(unique_idx)
    inner_missing_pct = (
        round((inner_missing / inner_expected) * 100.0, 3) if inner_expected > 0 else 0.0
    )

    # 요청 전체 구간 [start_ts, end_ts] 결측
    window_expected = inner_expected
    window_missing = inner_missing
    if freq and start_ts is not None and end_ts is not None:
        w_start = _to_kst_timestamp(start_ts)
        w_end = _to_kst_timestamp(end_ts)
        expected_win = pd.date_range(start=w_start, end=w_end, freq=freq)
        window_expected = len(expected_win)
        window_missing = len(expected_win.difference(unique_idx))
    window_missing_pct = (
        round((window_missing / window_expected) * 100.0, 3)
        if window_expected > 0
        else 0.0
    )

    # 평가 구간 [eval_start_ts, end_ts] 및 워밍업 봉 수 검증
    eval_bars = len(unique_idx)
    eval_expected = window_expected
    eval_missing = window_missing
    warmup_bars = 0
    warmup_ok = True
    if freq and eval_start_ts is not None and end_ts is not None:
        e_start = _to_kst_timestamp(eval_start_ts)
        w_end = _to_kst_timestamp(end_ts)
        expected_eval = pd.date_range(start=e_start, end=w_end, freq=freq)
        eval_idx = unique_idx[(unique_idx >= e_start) & (unique_idx <= w_end)]
        eval_bars = len(eval_idx)
        eval_expected = len(expected_eval)
        eval_missing = len(expected_eval.difference(eval_idx))
        warmup_bars = int((unique_idx < e_start).sum())
        warmup_ok = warmup_bars >= min_warmup_bars
    eval_missing_pct = (
        round((eval_missing / eval_expected) * 100.0, 3) if eval_expected > 0 else 0.0
    )

    invalid_rows = clean_stats["invalid_ohlcv_rows"] if clean_stats else 0
    off_grid_rows = (
        clean_stats["off_grid_rows"]
        if clean_stats
        else int((~_grid_aligned_mask(unique_idx, interval)).sum())
    )
    dup_removed = clean_stats["duplicates_removed"] if clean_stats else 0

    gap_count, max_gap_bars, max_gap_minutes, top_gaps = _compute_gaps(
        unique_idx, delta
    )

    # minute5 전용: 평가 구간 내 엄격한 완전봉(15분 count==3, 30분 count==6) 비율
    mtf_stats: dict[str, Any] = {}
    if interval == "minute5":
        df_dedup = df.copy()
        df_dedup.index = idx
        df_dedup = df_dedup[~df_dedup.index.duplicated(keep="last")].sort_index()
        if eval_start_ts is not None and end_ts is not None:
            e_start = _to_kst_timestamp(eval_start_ts)
            w_end = _to_kst_timestamp(end_ts)
            df_eval = df_dedup.loc[
                (df_dedup.index >= e_start) & (df_dedup.index <= w_end)
            ]
            exp_15m = int(eval_expected // 3)
            exp_30m = int(eval_expected // 6)
        else:
            df_eval = df_dedup
            exp_15m = int(inner_expected // 3)
            exp_30m = int(inner_expected // 6)

        c15 = len(resample_complete_bars(df_eval, target_minutes=15, base_minutes=5))
        c30 = len(resample_complete_bars(df_eval, target_minutes=30, base_minutes=5))
        mtf_stats = {
            "complete_15m_bars": c15,
            "expected_15m_bars": exp_15m,
            "complete_15m_pct": round((c15 / exp_15m) * 100.0, 2) if exp_15m > 0 else 0.0,
            "complete_30m_bars": c30,
            "expected_30m_bars": exp_30m,
            "complete_30m_pct": round((c30 / exp_30m) * 100.0, 2) if exp_30m > 0 else 0.0,
        }

    coverage_ok = True
    if start_ts is not None and end_ts is not None and len(unique_idx) > 0:
        boundary_tolerance = pd.Timedelta(hours=1)
        coverage_ok = (
            actual_start <= _to_kst_timestamp(start_ts) + boundary_tolerance
            and actual_end >= _to_kst_timestamp(end_ts) - boundary_tolerance
        )

    return {
        # valid는 행 자체의 기본 무결성만 뜻합니다. 거래가 없어서 생략된 봉과
        # API 수집 누락은 OHLCV만으로 구별할 수 없으므로 missing을 확정 결측으로 해석하지 않습니다.
        "valid": dup_count == 0 and off_grid_rows == 0 and len(unique_idx) > 0,
        "coverage_ok": coverage_ok,
        "count": int(len(unique_idx)),
        "start": actual_start,
        "end": actual_end,
        "duplicates": dup_count,
        "duplicates_removed": dup_removed,
        "invalid_rows": invalid_rows,
        "off_grid_rows": off_grid_rows,
        "missing": window_missing,
        "inner_expected": inner_expected,
        "inner_missing": inner_missing,
        "inner_missing_pct": inner_missing_pct,
        "window_expected": window_expected,
        "window_missing": window_missing,
        "window_missing_pct": window_missing_pct,
        "eval_bars": eval_bars,
        "eval_expected": eval_expected,
        "eval_missing": eval_missing,
        "eval_missing_pct": eval_missing_pct,
        "warmup_bars": warmup_bars,
        "warmup_ok": warmup_ok,
        "gap_count": gap_count,
        "max_gap_bars": max_gap_bars,
        "max_gap_minutes": max_gap_minutes,
        "top_gaps": top_gaps,
        **mtf_stats,
    }


def get_top_volume_tickers(
    limit: int = 30,
    min_price: float = 100.0,
    exclude_tickers: set[str] | None = None,
    max_retries: int = 4,
    retry_delay: float = 1.0,
    request_interval: float = 0.15,
) -> list[dict[str, Any]]:
    """
    업비트 KRW 마켓의 현재가와 24시간 거래대금을 조회해 거래대금 상위 종목을 반환합니다.
    - scanner.py와 독립 동작하며 exclude_tickers로 KRW-BTC를 제외한 뒤 상위 N개를 뽑을 수 있습니다.
    """
    if limit <= 0:
        raise ValueError("limit은 1 이상이어야 합니다.")
    if min_price < 0:
        raise ValueError("min_price는 0 이상이어야 합니다.")
    if max_retries < 1:
        raise ValueError("max_retries는 1 이상이어야 합니다.")
    if request_interval < 0 or retry_delay < 0:
        raise ValueError("대기 시간은 0 이상이어야 합니다.")

    excludes = set(exclude_tickers or set())
    try:
        all_tickers = pyupbit.get_tickers(fiat="KRW")
    except Exception as exc:
        print(f"[오류] KRW 마켓 종목 목록 조회 예외: {exc}")
        return []

    if not all_tickers:
        print("[오류] KRW 마켓 종목 목록 조회 실패")
        return []

    url = "https://api.upbit.com/v1/ticker"
    market_data: list[dict[str, Any]] = []
    chunk_size = 100

    for i in range(0, len(all_tickers), chunk_size):
        chunk = all_tickers[i : i + chunk_size]
        params = {"markets": ",".join(chunk)}
        response_data = None

        for attempt in range(1, max_retries + 1):
            wait_sec = min(retry_delay * (2 ** (attempt - 1)), 15.0)
            try:
                resp = requests.get(url, params=params, timeout=8)
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after:
                        try:
                            wait_sec = max(wait_sec, float(retry_after))
                        except ValueError:
                            pass
                    raise requests.HTTPError("HTTP 429 Too Many Requests")
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, list):
                    raise ValueError(f"예상치 못한 응답 형식: {type(data).__name__}")
                response_data = data
                break
            except (requests.RequestException, ValueError) as exc:
                print(
                    f"[경고] ticker 일괄 조회 실패 "
                    f"(시도 {attempt}/{max_retries}, 구간 {i}~{i + len(chunk)}): {exc}"
                )
                if attempt < max_retries:
                    time.sleep(wait_sec)

        if response_data is None:
            print("[중단] 일부 마켓 데이터 조회 최종 실패로 유니버스 조회를 중단합니다.")
            return []

        for item in response_data:
            if not isinstance(item, dict):
                continue
            ticker = item.get("market")
            trade_price = item.get("trade_price")
            acc_trade_price_24h = item.get("acc_trade_price_24h")
            if ticker is None or trade_price is None or acc_trade_price_24h is None:
                continue
            if ticker in excludes:
                continue
            current_price = float(trade_price)
            trade_value_24h = float(acc_trade_price_24h)
            if current_price < min_price:
                continue
            market_data.append(
                {
                    "ticker": ticker,
                    "current_price": current_price,
                    "trade_value_24h": trade_value_24h,
                }
            )
        time.sleep(request_interval)

    market_data.sort(key=lambda x: x["trade_value_24h"], reverse=True)
    return market_data[:limit]


def _fetch_single_batch(
    ticker: str,
    interval: str,
    batch_size: int,
    to: str | None,
    max_retries: int,
    retry_delay: float,
    max_retry_delay: float = 15.0,
) -> pd.DataFrame | None:
    """단일 200봉 배치를 지수 백오프로 재시도 조회합니다 (최종 실패 시 None)."""
    for attempt in range(1, max_retries + 1):
        try:
            res = pyupbit.get_ohlcv(ticker, interval=interval, count=batch_size, to=to)
            if res is not None and not res.empty:
                return res
            print(
                f"[경고] {ticker} ({interval}) 빈 응답 "
                f"(시도 {attempt}/{max_retries}, to={to})"
            )
        except Exception as exc:
            print(
                f"[경고] {ticker} ({interval}) 조회 오류 "
                f"(시도 {attempt}/{max_retries}, to={to}): {exc}"
            )

        if attempt < max_retries:
            wait_sec = min(retry_delay * (2 ** (attempt - 1)), max_retry_delay)
            time.sleep(wait_sec)
    return None


def fetch_ohlcv_range(
    ticker: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    interval: str = "minute5",
    max_retries: int = 4,
    retry_delay: float = 1.0,
    request_interval: float = 0.18,
    max_batches: int | None = None,
    log_every: int = 20,
) -> tuple[pd.DataFrame | None, dict[str, int]]:
    """
    공통 날짜 구간 [start_ts, end_ts](KST 양끝 포함)의 캔들을 수집합니다.
    - 루프 내부 반복 concat 제거 (set으로 고유 타임스탬프만 O(1) 추적 후 종료 시 1회 병합)
    - start_ts 이전으로 넘어가면 종료하고 [start_ts, end_ts]로 정확히 절단
    - 중간 실패 시 불완전 데이터를 반환하지 않고 (None, {}) 반환 (Fail-Fast)
    """
    delta = _bar_delta(interval)
    start_kst = _to_kst_timestamp(start_ts)
    end_kst = _to_kst_timestamp(end_ts)
    if start_kst > end_kst:
        raise ValueError(f"start_ts({start_kst})가 end_ts({end_kst})보다 늦습니다.")

    expected_bars = int(math.floor((end_kst - start_kst) / delta)) + 1
    if max_batches is None:
        max_batches = max(20, int(math.ceil(expected_bars / 190)) + 20)

    # `to`가 배타적(exclusive)이어도 end_kst 봉까지 누락 없이 포함하도록 +1봉 시점에서 시작
    to: str | None = _format_upbit_to_utc(end_kst + delta)
    last_to: str | None = None
    dfs: list[pd.DataFrame] = []
    seen_timestamps: set[pd.Timestamp] = set()
    oldest_ts: pd.Timestamp | None = None
    batch_num = 0

    while (oldest_ts is None or oldest_ts > start_kst) and batch_num < max_batches:
        batch_num += 1
        batch_size = 200
        raw_df = _fetch_single_batch(
            ticker=ticker,
            interval=interval,
            batch_size=batch_size,
            to=to,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        if raw_df is None or raw_df.empty:
            print(f"[중단] {ticker} ({interval}) 배치 {batch_num} 최종 실패로 수집 중단 (to={to})")
            return None, {}

        norm_df = raw_df.copy()
        idx = _to_kst_index(norm_df.index)
        valid_ts = ~idx.isna()
        norm_df = norm_df.loc[valid_ts].copy()
        norm_df.index = idx[valid_ts]
        if norm_df.empty:
            print(f"[중단] {ticker} ({interval}) 배치 {batch_num} 유효 타임스탬프 없음")
            return None, {}

        dfs.append(norm_df)
        new_ts = set(norm_df.index) - seen_timestamps
        added_count = len(new_ts)
        seen_timestamps.update(new_ts)

        batch_min = norm_df.index.min()
        batch_max = norm_df.index.max()
        oldest_ts = batch_min if oldest_ts is None else min(oldest_ts, batch_min)

        should_log = (
            batch_num == 1
            or batch_num % max(1, log_every) == 0
            or oldest_ts <= start_kst
            or len(raw_df) < batch_size
        )
        if should_log:
            print(
                f"  [배치 {batch_num:3d}] to(UTC)={to} | 수신={len(raw_df):3d} "
                f"({batch_min.strftime('%m-%d %H:%M')}~{batch_max.strftime('%m-%d %H:%M')}) | "
                f"신규={added_count:3d} | 누적고유={len(seen_timestamps):,}"
            )

        if added_count == 0:
            if oldest_ts > start_kst:
                print(
                    f"[중단] {ticker} 페이지네이션 진행 정체: "
                    f"요청 시작 시각({start_kst})까지 도달하지 못했습니다."
                )
                return None, {}
            break

        next_to = _format_upbit_to_utc(oldest_ts)
        if next_to == last_to:
            print(f"  [안내] {ticker} 동일 조회 경계 도달(to={next_to}), 종료")
            break
        last_to = next_to
        to = next_to

        if len(raw_df) < batch_size:
            print(f"  [안내] {ticker} 과거 데이터 소진 (요청 {batch_size}개 중 {len(raw_df)}개 수신)")
            break

        if oldest_ts > start_kst:
            time.sleep(request_interval)

    if batch_num >= max_batches and oldest_ts is not None and oldest_ts > start_kst:
        print(
            f"[중단] {ticker} max_batches({max_batches}) 한도 도달: "
            f"요청 시작 시각({start_kst})까지 수집하지 못했습니다."
        )
        return None, {}

    if not dfs:
        return None, {}

    combined = pd.concat(dfs, axis=0)
    cleaned, clean_stats = clean_ohlcv(combined, interval=interval)
    trimmed = cleaned.loc[(cleaned.index >= start_kst) & (cleaned.index <= end_kst)].copy()
    clean_stats["window_trimmed_out"] = int(len(cleaned) - len(trimmed))
    clean_stats["clean_rows"] = int(len(trimmed))
    return trimmed, clean_stats


def fetch_ohlcv_bulk(
    ticker: str,
    interval: str = "minute5",
    count: int = 1000,
    max_retries: int = 4,
    retry_delay: float = 1.0,
    request_interval: float = 0.18,
    log_every: int = 20,
) -> pd.DataFrame | None:
    """기존 count 기반 인터페이스 하위 호환 래퍼 (반복 concat 제거 + 품질 정제 포함)."""
    if count <= 0:
        raise ValueError("count는 1 이상이어야 합니다.")

    dfs: list[pd.DataFrame] = []
    seen_timestamps: set[pd.Timestamp] = set()
    oldest_ts: pd.Timestamp | None = None
    last_to: str | None = None
    to: str | None = None
    batch_num = 0
    max_batches = max(20, int(math.ceil(count / 190)) + 20)

    while len(seen_timestamps) < count and batch_num < max_batches:
        batch_num += 1
        batch_size = min(count - len(seen_timestamps), 200)
        raw_df = _fetch_single_batch(
            ticker=ticker,
            interval=interval,
            batch_size=batch_size,
            to=to,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        if raw_df is None or raw_df.empty:
            print(f"[중단] {ticker} ({interval}) 중간 데이터 조회 최종 실패로 수집을 중단합니다.")
            return None

        norm_df = raw_df.copy()
        idx = _to_kst_index(norm_df.index)
        valid_ts = ~idx.isna()
        norm_df = norm_df.loc[valid_ts].copy()
        norm_df.index = idx[valid_ts]
        if norm_df.empty:
            return None

        dfs.append(norm_df)
        new_ts = set(norm_df.index) - seen_timestamps
        added_count = len(new_ts)
        seen_timestamps.update(new_ts)
        batch_min = norm_df.index.min()
        oldest_ts = batch_min if oldest_ts is None else min(oldest_ts, batch_min)

        if batch_num == 1 or batch_num % max(1, log_every) == 0 or len(seen_timestamps) >= count:
            print(
                f"  [배치 {batch_num:3d}] to(UTC)={to or '최신'} | "
                f"수신={len(raw_df):3d} | 신규={added_count:3d} | 누적고유={len(seen_timestamps):,}"
            )

        if added_count == 0 or len(raw_df) < batch_size:
            break

        next_to = _format_upbit_to_utc(oldest_ts)
        if next_to == last_to:
            break
        last_to = next_to
        to = next_to

        if len(seen_timestamps) < count:
            time.sleep(request_interval)

    if not dfs:
        return None

    combined = pd.concat(dfs, axis=0)
    cleaned, _ = clean_ohlcv(combined, interval=interval)
    if len(cleaned) > count:
        cleaned = cleaned.iloc[-count:].copy()
    return cleaned


def _atomic_save_csv(df: pd.DataFrame, filepath: Path) -> None:
    """임시 파일에 먼저 기록한 뒤 교체해 중단 시 파일 손상을 방지합니다."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{filepath.stem}_",
        suffix=".tmp",
        dir=str(filepath.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, encoding="utf-8")
        os.replace(tmp_path, filepath)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _check_existing_covers_window(
    filepath: Path,
    interval: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    eval_start_ts: pd.Timestamp,
    min_warmup_bars: int,
) -> tuple[bool, pd.DataFrame | None, dict[str, Any]]:
    """기존 CSV가 유효하고 목표 구간(워밍업 포함)을 충분히 덮는지 검사합니다."""
    if not filepath.exists():
        return False, None, {}
    try:
        raw = pd.read_csv(filepath, index_col=0, parse_dates=True)
        cleaned, clean_stats = clean_ohlcv(raw, interval=interval)
    except Exception as exc:
        print(f"  [재수집] 기존 파일 읽기 실패 ({filepath.name}): {exc}")
        return False, None, {}

    if cleaned.empty:
        return False, None, {}

    report = validate_ohlcv(
        cleaned,
        interval=interval,
        start_ts=start_ts,
        end_ts=end_ts,
        eval_start_ts=eval_start_ts,
        min_warmup_bars=min_warmup_bars,
        clean_stats=clean_stats,
    )
    tolerance = pd.Timedelta(hours=1)
    covers_start = report["start"] <= (_to_kst_timestamp(start_ts) + tolerance)
    covers_end = report["end"] >= (_to_kst_timestamp(end_ts) - tolerance)
    ok = (
        report["valid"]
        and report["invalid_rows"] == 0
        and report["duplicates_removed"] == 0
        and covers_start
        and covers_end
        and report["warmup_ok"]
    )
    if not ok:
        print(
            f"  [재수집] 기존 파일 구간/품질 미달 "
            f"({report['start'].strftime('%Y-%m-%d %H:%M')} ~ {report['end'].strftime('%Y-%m-%d %H:%M')}, "
            f"count={report['count']:,})"
        )
    return ok, cleaned, report


def _export_derived_mtf(
    df_5m: pd.DataFrame,
    ticker: str,
    save_dir: Path,
) -> list[str]:
    """원본 5분봉을 건드리지 않고 완전봉 기준 15분·30분 파생 CSV를 별도 저장합니다."""
    saved: list[str] = []
    for minutes in (15, 30):
        mtf = resample_complete_bars(df_5m, target_minutes=minutes, base_minutes=5)
        out_path = save_dir / f"{ticker}_minute{minutes}.csv"
        _atomic_save_csv(mtf, out_path)
        saved.append(str(out_path))
    return saved


def save_ohlcv_csv(
    ticker: str,
    interval: str = "minute5",
    count: int = 1000,
    save_dir: str | Path = DEFAULT_DATA_DIR,
) -> str | None:
    """단일 종목 count 기반 수집·검증·원자적 저장 (하위 호환 유지)."""
    target_dir = Path(save_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    df = fetch_ohlcv_bulk(ticker, interval=interval, count=count)
    if df is None or df.empty:
        print(f"[실패] {ticker} ({interval}) 불완전하거나 빈 데이터이므로 저장하지 않습니다.")
        return None

    report = validate_ohlcv(df, interval=interval)
    filepath = target_dir / f"{ticker}_{interval}.csv"
    _atomic_save_csv(df, filepath)

    print(
        f"[저장 완료] {filepath} ({report['count']:,}개)\n"
        f"[검증 리포트] 기간: {report['start']} ~ {report['end']} | "
        f"중복: {report['duplicates']}개 | 내부결측: {report['inner_missing']}개 "
        f"({report['inner_missing_pct']:.2f}%)"
    )
    return str(filepath)


def _to_report_row(
    ticker: str,
    status: str,
    report: dict[str, Any],
    clean_stats: dict[str, int],
    filepath: Path,
) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "status": status,
        "coverage_ok": report.get("coverage_ok", False),
        "rows": report.get("count", 0),
        "start_kst": str(report.get("start", "")),
        "end_kst": str(report.get("end", "")),
        "duplicates_removed": report.get("duplicates_removed", 0),
        "invalid_ohlcv_rows": report.get("invalid_rows", 0),
        "off_grid_rows": report.get("off_grid_rows", 0),
        "value_filled_rows": clean_stats.get("value_filled_rows", 0),
        "warmup_bars": report.get("warmup_bars", 0),
        "warmup_ok": report.get("warmup_ok", False),
        "window_expected": report.get("window_expected", 0),
        "window_missing": report.get("window_missing", 0),
        "window_missing_pct": report.get("window_missing_pct", 0.0),
        "eval_expected": report.get("eval_expected", 0),
        "eval_missing": report.get("eval_missing", 0),
        "eval_missing_pct": report.get("eval_missing_pct", 0.0),
        "gap_count": report.get("gap_count", 0),
        "max_gap_bars": report.get("max_gap_bars", 0),
        "max_gap_minutes": report.get("max_gap_minutes", 0.0),
        "complete_15m_bars": report.get("complete_15m_bars", ""),
        "complete_15m_pct": report.get("complete_15m_pct", ""),
        "complete_30m_bars": report.get("complete_30m_bars", ""),
        "complete_30m_pct": report.get("complete_30m_pct", ""),
        "saved_path": str(filepath),
    }


def collect_universe_range(
    top_n: int = 30,
    min_price: float = 100.0,
    interval: str = "minute5",
    eval_days: int = 90,
    warmup_days: int = 2,
    end_date: str = "auto",
    min_warmup_bars: int = 360,
    btc_ticker: str = BTC_TICKER,
    save_dir: str | Path = DEFAULT_DATA_DIR,
    report_dir: str | Path | None = None,
    request_interval: float = 0.18,
    max_retries: int = 4,
    retry_delay: float = 1.0,
    skip_existing: bool = True,
    export_mtf: bool = False,
    tickers_override: list[str] | None = None,
) -> dict[str, Any]:
    """
    워밍업 + 90일(기본) 공통 날짜 구간으로 BTC + 거래대금 상위 N개 알트 5분봉을 수집합니다.
    - 원본 `*_minute5.csv`는 보존하고, 품질 리포트·메타 JSON은 `reports/` 폴더에 분리 저장합니다.
    """
    if top_n <= 0 and not tickers_override:
        raise ValueError("top_n은 1 이상이어야 합니다.")
    if min_price < 0:
        raise ValueError("min_price는 0 이상이어야 합니다.")
    if request_interval < 0 or retry_delay < 0:
        raise ValueError("대기 시간은 0 이상이어야 합니다.")
    if max_retries < 1:
        raise ValueError("max_retries는 1 이상이어야 합니다.")

    target_dir = Path(save_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(report_dir) if report_dir is not None else target_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    window = resolve_collection_window(
        interval=interval,
        eval_days=eval_days,
        warmup_days=warmup_days,
        end_date=end_date,
    )
    start_ts = window["start_ts"]
    eval_start_ts = window["eval_start_ts"]
    dev_end_ts = window["dev_end_ts"]
    val_start_ts = window["val_start_ts"]
    end_ts = window["end_ts"]

    universe_details: list[dict[str, Any]] = []
    if tickers_override:
        tickers = list(dict.fromkeys(tickers_override))
        if btc_ticker not in tickers:
            tickers.insert(0, btc_ticker)
        universe_source = "manual_override"
    else:
        print(
            f"[유니버스 선별] KRW 마켓 현재가 {min_price:,.0f}원 이상, "
            f"{btc_ticker} 제외 거래대금 상위 {top_n}개 추출 중..."
        )
        top_alts = get_top_volume_tickers(
            limit=top_n,
            min_price=min_price,
            exclude_tickers={btc_ticker},
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        if not top_alts:
            print("[중단] 거래대금 상위 종목 조회 실패")
            return {"saved": [], "skipped": [], "failed": []}
        universe_details = top_alts
        tickers = [btc_ticker] + [item["ticker"] for item in top_alts]
        universe_source = f"upbit_top_{top_n}_excl_btc_plus_btc"

    print(
        f"\n=== V3.0 {interval} 수집 시작 ===\n"
        f"- 대상 종목: {len(tickers)}개 ({btc_ticker} 포함)\n"
        f"- 워밍업 구간: {start_ts.strftime('%Y-%m-%d %H:%M')} ~ "
        f"{(eval_start_ts - _bar_delta(interval)).strftime('%Y-%m-%d %H:%M')} KST ({warmup_days}일)\n"
        f"- 평가 구간  : {eval_start_ts.strftime('%Y-%m-%d %H:%M')} ~ "
        f"{end_ts.strftime('%Y-%m-%d %H:%M')} KST ({eval_days}일)\n"
        f"  · 개발(60일 기준): {eval_start_ts.strftime('%Y-%m-%d')} ~ {dev_end_ts.strftime('%Y-%m-%d')}\n"
        f"  · 검증(30일 기준): {val_start_ts.strftime('%Y-%m-%d')} ~ {end_ts.strftime('%Y-%m-%d')}\n"
        f"- 저장 경로  : {target_dir}\n"
        f"- 리포트 경로: {rep_dir}\n"
    )

    t0 = time.monotonic()
    saved_tickers: list[str] = []
    skipped_tickers: list[str] = []
    failed_tickers: list[str] = []
    report_rows: list[dict[str, Any]] = []
    gap_details: dict[str, list[dict[str, Any]]] = {}

    for idx, ticker in enumerate(tickers, start=1):
        filepath = target_dir / f"{ticker}_{interval}.csv"
        print(f"[{idx}/{len(tickers)}] {ticker} 처리 중...")

        if skip_existing:
            covers, existing_df, existing_report = _check_existing_covers_window(
                filepath=filepath,
                interval=interval,
                start_ts=start_ts,
                end_ts=end_ts,
                eval_start_ts=eval_start_ts,
                min_warmup_bars=min_warmup_bars,
            )
            if covers and existing_df is not None:
                if export_mtf and interval == "minute5":
                    _export_derived_mtf(existing_df, ticker, target_dir)
                skipped_tickers.append(ticker)
                gap_details[ticker] = existing_report.get("top_gaps", [])
                report_rows.append(
                    _to_report_row(ticker, "skipped_valid", existing_report, {}, filepath)
                )
                print(
                    f"  [건너뜀] 기존 파일 유효 (bars={existing_report['count']:,}, "
                    f"eval결측={existing_report['eval_missing_pct']:.2f}%, "
                    f"15m완전={existing_report.get('complete_15m_pct', '-')}%, "
                    f"30m완전={existing_report.get('complete_30m_pct', '-')}%)"
                )
                continue

        df, clean_stats = fetch_ohlcv_range(
            ticker=ticker,
            start_ts=start_ts,
            end_ts=end_ts,
            interval=interval,
            max_retries=max_retries,
            retry_delay=retry_delay,
            request_interval=request_interval,
        )
        if df is None or df.empty:
            failed_tickers.append(ticker)
            report_rows.append(
                {"ticker": ticker, "status": "failed", "rows": 0, "saved_path": ""}
            )
            print(f"  [실패] {ticker} 저장 생략 (기존 파일이 있어도 덮어쓰지 않음)")
            continue

        report = validate_ohlcv(
            df,
            interval=interval,
            start_ts=start_ts,
            end_ts=end_ts,
            eval_start_ts=eval_start_ts,
            min_warmup_bars=min_warmup_bars,
            clean_stats=clean_stats,
        )

        if not report.get("coverage_ok", False):
            failed_tickers.append(ticker)
            report_rows.append(
                _to_report_row(ticker, "insufficient_range", report, clean_stats, filepath)
            )
            print(
                f"  [범위 부족] {ticker} 요청 구간을 충분히 덮지 못해 저장하지 않습니다. "
                f"실제={report['start']} ~ {report['end']}"
            )
            continue

        _atomic_save_csv(df, filepath)
        if export_mtf and interval == "minute5":
            _export_derived_mtf(df, ticker, target_dir)

        saved_tickers.append(ticker)
        gap_details[ticker] = report.get("top_gaps", [])
        report_rows.append(_to_report_row(ticker, "saved", report, clean_stats, filepath))

        mtf_msg = ""
        if interval == "minute5":
            mtf_msg = (
                f" | 15m완전={report['complete_15m_pct']:.2f}%"
                f" | 30m완전={report['complete_30m_pct']:.2f}%"
            )
        print(
            f"  [저장] {filepath.name} | {report['count']:,}봉 "
            f"({report['start'].strftime('%Y-%m-%d %H:%M')}~{report['end'].strftime('%Y-%m-%d %H:%M')}) | "
            f"중복제거={clean_stats['duplicates_removed']} | 이상치제거={clean_stats['invalid_ohlcv_rows']} | "
            f"eval결측={report['eval_missing']} ({report['eval_missing_pct']:.2f}%) | "
            f"공백구간={report['gap_count']}건{mtf_msg}"
        )

    elapsed_min = (time.monotonic() - t0) / 60.0
    report_df = pd.DataFrame(report_rows)
    report_csv_path = rep_dir / f"quality_report_{interval}.csv"
    _atomic_save_csv(report_df, report_csv_path)

    meta = {
        "collected_at_kst": pd.Timestamp(datetime.now(KST_TZ)).isoformat(),
        "interval": interval,
        "timestamp_convention": "candle_open_time_Asia_Seoul_ISO8601",
        "universe_source": universe_source,
        "survivorship_bias_note": (
            "현재 시점 24시간 거래대금 상위 종목 기준 과거 수집이므로 생존자 편향이 존재합니다."
        ),
        "data_gap_interpretation": (
            "window_missing/eval_missing은 해당 시간 슬롯에 캔들이 관측되지 않은 수입니다. "
            "업비트의 무체결 봉 생략과 API/수집 누락을 OHLCV만으로 구분할 수 없습니다."
        ),
        "eval_days": eval_days,
        "warmup_days": warmup_days,
        "min_warmup_bars": min_warmup_bars,
        "min_price": min_price,
        "top_n": top_n,
        "btc_ticker": btc_ticker,
        "export_mtf": export_mtf,
        "window": {k: v.isoformat() for k, v in window.items()},
        "elapsed_minutes": round(elapsed_min, 2),
        "counts": {
            "requested": len(tickers),
            "saved": len(saved_tickers),
            "skipped_valid": len(skipped_tickers),
            "failed": len(failed_tickers),
        },
        "saved_tickers": saved_tickers,
        "skipped_tickers": skipped_tickers,
        "failed_tickers": failed_tickers,
        "universe_snapshot": universe_details,
        "top_gaps_by_ticker": gap_details,
    }
    meta_path = rep_dir / f"collection_meta_{interval}.json"
    tmp_meta = meta_path.with_suffix(".json.tmp")
    try:
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_meta, meta_path)
    except Exception:
        tmp_meta.unlink(missing_ok=True)
        raise

    print(
        f"\n=== 수집 완료 ({elapsed_min:.1f}분 소요) ===\n"
        f"- 저장: {len(saved_tickers)}개 | 유효건너뜀: {len(skipped_tickers)}개 | 실패: {len(failed_tickers)}개\n"
        f"- 품질 리포트: {report_csv_path}\n"
        f"- 메타 정보  : {meta_path}"
    )
    if failed_tickers:
        print(f"- 실패 종목  : {', '.join(failed_tickers)}")
    return meta


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V3.0 업비트 5분봉 날짜 구간 대량 수집기 (품질 검증·리포트 포함)"
    )
    parser.add_argument(
        "--top-n", type=int, default=30, help="BTC 제외 거래대금 상위 종목 수 (기본 30)"
    )
    parser.add_argument(
        "--min-price", type=float, default=100.0, help="최소 현재가(원) (기본 100)"
    )
    parser.add_argument(
        "--eval-days", type=int, default=90, help="평가 구간 일수 (기본 90)"
    )
    parser.add_argument(
        "--warmup-days", type=int, default=2, help="워밍업 구간 일수 (기본 2)"
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default="auto",
        help="종료일 YYYY-MM-DD 또는 auto(어제)",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default="minute5",
        choices=list(INTERVAL_TO_FREQ.keys()),
    )
    parser.add_argument("--save-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--request-interval", type=float, default=0.18, help="배치 간 대기(초)"
    )
    parser.add_argument(
        "--max-retries", type=int, default=4, help="배치 실패 시 최대 재시도"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="유효한 기존 파일도 강제 재수집"
    )
    parser.add_argument(
        "--export-mtf", action="store_true", help="완전봉 15·30분 CSV도 별도 저장"
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help="수동 종목 지정 (예: KRW-BTC KRW-ETH)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    collect_universe_range(
        top_n=args.top_n,
        min_price=args.min_price,
        interval=args.interval,
        eval_days=args.eval_days,
        warmup_days=args.warmup_days,
        end_date=args.end_date,
        save_dir=args.save_dir,
        request_interval=args.request_interval,
        max_retries=args.max_retries,
        skip_existing=not args.overwrite,
        export_mtf=args.export_mtf,
        tickers_override=args.tickers,
    )