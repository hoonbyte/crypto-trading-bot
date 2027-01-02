import time
import pandas as pd
import pyupbit
import requests


def get_top_volume_tickers(
    limit: int = 30,
    min_price: float = 100.0,
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> list[dict]:
    """
    업비트 KRW 마켓 전체 종목의 현재가와 24시간 거래대금을 일괄 조회한 뒤,
    현재가 min_price 이상이면서 거래대금 상위 limit개 종목을 반환합니다.
    (Fail-Fast + 일시적 오류 재시도 + 응답 구조 검증)
    """
    try:
        all_tickers = pyupbit.get_tickers(fiat="KRW")
    except Exception as e:
        print(f"[오류] KRW 마켓 종목 목록 조회 예외: {e}")
        return []

    if not all_tickers:
        print("[오류] KRW 마켓 종목 목록 조회 실패")
        return []

    url = "https://api.upbit.com/v1/ticker"
    market_data = []
    chunk_size = 100

    for i in range(0, len(all_tickers), chunk_size):
        chunk = all_tickers[i : i + chunk_size]
        params = {"markets": ",".join(chunk)}
        response_data = None

        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.get(url, params=params, timeout=5)
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, list):
                    raise ValueError(f"예상치 못한 응답 형식: {type(data).__name__}")
                response_data = data
                break
            except (requests.RequestException, ValueError) as e:
                print(
                    f"[경고] ticker 일괄 조회 실패 "
                    f"(시도 {attempt}/{max_retries}, 구간 {i}~{i + len(chunk)}): {e}"
                )
                if attempt < max_retries:
                    time.sleep(retry_delay)

        if response_data is None:
            print("[중단] 일부 마켓 데이터 조회 최종 실패로 이번 스캔을 중단합니다.")
            return []

        for item in response_data:
            if not isinstance(item, dict):
                continue
            ticker = item.get("market")
            trade_price = item.get("trade_price")
            acc_trade_price_24h = item.get("acc_trade_price_24h")
            if ticker is None or trade_price is None or acc_trade_price_24h is None:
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
        time.sleep(0.12)

    market_data.sort(key=lambda x: x["trade_value_24h"], reverse=True)
    return market_data[:limit]


def get_orderbook_spread_pct(ticker: str) -> float | None:
    """특정 종목의 최우선 매도/매수 호가 스프레드(%)를 중간가 기준으로 계산합니다."""
    try:
        ob = pyupbit.get_orderbook(ticker)
        if not ob or not ob.get("orderbook_units"):
            print(f"[호가 조회 오류] {ticker}: 비어 있는 호가 데이터")
            return None
        top_unit = ob["orderbook_units"][0]
        ask_price = float(top_unit["ask_price"])
        bid_price = float(top_unit["bid_price"])
        if bid_price <= 0 or ask_price <= 0:
            return None
        mid_price = (ask_price + bid_price) / 2
        return ((ask_price - bid_price) / mid_price) * 100
    except Exception as e:
        print(f"[호가 조회 오류] {ticker}: {e}")
        return None


def calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
    """표준 ATR(Average True Range) 계산 (직전 마감 봉 iloc[-2] 기준)"""
    if df is None or len(df) < period + 2:
        return 0.0

    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=period).mean()
    return float(atr.iloc[-2])


def check_btc_market_safe(drop_limit_pct: float = -1.0) -> tuple[bool, str]:
    """BTC 최근 5분 / 15분 급락 여부 확인 (조회 실패 시 안전하게 False 반환)"""
    try:
        df = pyupbit.get_ohlcv("KRW-BTC", interval="minute5", count=10)
    except Exception as e:
        return False, f"BTC 데이터 조회 예외: {e}"

    if df is None or len(df) < 5:
        return False, "BTC 데이터 조회 실패"

    ret_5m = (df["close"].iloc[-2] / df["close"].iloc[-3] - 1) * 100
    ret_15m = (df["close"].iloc[-2] / df["close"].iloc[-5] - 1) * 100

    if ret_5m <= drop_limit_pct or ret_15m <= drop_limit_pct:
        return False, f"BTC 급락 감지 (5분: {ret_5m:.2f}%, 15분: {ret_15m:.2f}%)"

    return True, f"BTC 정상 (5분: {ret_5m:.2f}%, 15분: {ret_15m:.2f}%)"


def analyze_ticker(
    ticker: str,
    current_price: float,
    trade_value_24h: float,
    vol_mult: float = 2.5,
    max_upper_wick: float = 0.20,
    min_body_ratio: float = 0.50,
    max_spread_pct: float = 0.30,
) -> dict | None:
    """단일 코인에 대해 V2.3 진입 신호 조건을 검사합니다."""
    try:
        df = pyupbit.get_ohlcv(ticker, interval="minute5", count=40)
    except Exception as e:
        print(f"[캔들 조회 오류] {ticker}: {e}")
        return None

    if df is None or len(df) < 25:
        return None

    candle = df.iloc[-2]
    open_p = float(candle["open"])
    high_p = float(candle["high"])
    low_p = float(candle["low"])
    close_p = float(candle["close"])
    vol = float(candle["volume"])

    avg_vol_20 = float(df["volume"].iloc[-22:-2].mean())
    if avg_vol_20 <= 0:
        return None
    vol_ratio = vol / avg_vol_20

    candle_range = high_p - low_p
    is_bullish = close_p > open_p
    if candle_range <= 0:
        body_ratio = 0.0
        upper_wick_ratio = 1.0
    else:
        body = close_p - open_p
        upper_wick = high_p - max(open_p, close_p)
        body_ratio = (body / candle_range) if is_bullish else 0.0
        upper_wick_ratio = upper_wick / candle_range

    atr_14 = calculate_atr(df, period=14)

    candle_passed = (
        is_bullish
        and vol_ratio >= vol_mult
        and upper_wick_ratio <= max_upper_wick
        and body_ratio >= min_body_ratio
    )

    spread_pct = None
    spread_passed = False
    if candle_passed:
        spread_pct = get_orderbook_spread_pct(ticker)
        spread_passed = (spread_pct is not None) and (spread_pct <= max_spread_pct)

    return {
        "ticker": ticker,
        "current_price": current_price,
        "close": close_p,
        "trade_value_24h_bil": round(trade_value_24h / 100_000_000, 1),
        "is_bullish": is_bullish,
        "vol_ratio": round(vol_ratio, 2),
        "body_ratio": round(body_ratio * 100, 1),
        "upper_wick_ratio": round(upper_wick_ratio * 100, 1),
        "atr_14": round(atr_14, 4),
        "spread_pct": round(spread_pct, 3) if spread_pct is not None else None,
        "passed": candle_passed and spread_passed,
    }


def scan_market(limit: int = 30, min_price: float = 100.0) -> tuple[list[dict], list[dict]]:
    """거래대금 상위 종목 선별 후 V2.3 조건 스캔 (진입 신호, 전체 분석 결과 반환)"""
    is_safe, msg = check_btc_market_safe()
    print(f"[시장 상태] {msg}")
    if not is_safe:
        print("[중단] BTC 급락 또는 조회 오류로 신규 매수 탐색을 건너뜁니다.")
        return [], []

    print(
        f"[유니버스 선별] 전체 KRW 마켓 중 현재가 {min_price:,.0f}원 이상 & 거래대금 상위 {limit}개 추출 중..."
    )
    top_tickers = get_top_volume_tickers(limit=limit, min_price=min_price)
    if not top_tickers:
        print("[경고] 조건을 충족하는 종목이 없습니다.")
        return [], []

    all_results = []
    signals = []
    print(f"[탐색 시작] 선별된 {len(top_tickers)}개 종목 5분봉 V2.3 조건 검사 중...")
    for item in top_tickers:
        result = analyze_ticker(
            ticker=item["ticker"],
            current_price=item["current_price"],
            trade_value_24h=item["trade_value_24h"],
        )
        if result:
            all_results.append(result)
            if result["passed"]:
                signals.append(result)
        time.sleep(0.12)

    all_results.sort(key=lambda x: x["vol_ratio"], reverse=True)
    signals.sort(key=lambda x: x["vol_ratio"], reverse=True)
    return signals, all_results


if __name__ == "__main__":
    signals, all_results = scan_market(limit=30, min_price=100.0)

    print(f"\n=== V2.3 진입 신호 포착: {len(signals)}개 ===")
    for item in signals:
        print(
            f"- {item['ticker']} | 현재가: {item['current_price']:,.0f}원 | "
            f"24h거래대금: {item['trade_value_24h_bil']:,.1f}억 | "
            f"거래량: {item['vol_ratio']}배 | 몸통: {item['body_ratio']}% | "
            f"윗꼬리: {item['upper_wick_ratio']}% | 스프레드: {item['spread_pct']}% | "
            f"ATR(14): {item['atr_14']}"
        )

    print("\n--- [참고] 거래량 배수 상위 5개 (조건 미달 포함) ---")
    for item in all_results[:5]:
        bull_str = "양봉" if item["is_bullish"] else "음봉"
        spread_str = f"{item['spread_pct']}%" if item["spread_pct"] is not None else "미조회"
        print(
            f"- {item['ticker']} ({bull_str}) | 거래량: {item['vol_ratio']}배 | "
            f"몸통: {item['body_ratio']}% | 윗꼬리: {item['upper_wick_ratio']}% | "
            f"스프레드: {spread_str} | ATR(14): {item['atr_14']}"
        )