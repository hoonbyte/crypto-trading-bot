import time
from pathlib import Path
import pandas as pd
import pyupbit

# 프로젝트 루트 기준 data 폴더 경로 고정
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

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


def validate_ohlcv(df: pd.DataFrame, interval: str = "minute5") -> dict:
    """수집된 캔들 데이터의 시간 범위, 중복, 결측 구간을 검증합니다."""
    if df is None or df.empty:
        return {"valid": False, "reason": "빈 데이터"}

    dup_count = int(df.index.duplicated().sum())
    start_ts = df.index.min()
    end_ts = df.index.max()

    missing_count = 0
    freq = INTERVAL_TO_FREQ.get(interval)
    if freq and len(df) >= 2:
        expected = pd.date_range(start=start_ts, end=end_ts, freq=freq)
        missing_count = max(0, len(expected) - len(df))

    return {
        "valid": dup_count == 0,
        "count": len(df),
        "start": start_ts,
        "end": end_ts,
        "duplicates": dup_count,
        "missing": missing_count,
    }


def fetch_ohlcv_bulk(
    ticker: str,
    interval: str = "minute5",
    count: int = 1000,
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> pd.DataFrame | None:
    """
    업비트 API에서 200개 제한을 넘어 지정한 count만큼 과거 캔들을 이어 붙여 수집합니다.
    - pyupbit 인덱스(KST)를 UTC로 변환(-9시간)해 `to` 파라미터로 전달
    - 배치별 수집 구간 로그 출력
    - 실패 시 불완전한 데이터를 반환하지 않고 None 반환 (Fail-Fast)
    """
    dfs = []
    seen_count = 0
    last_to = None
    to = None
    batch_num = 0

    while seen_count < count:
        batch_num += 1
        batch_size = min(count - seen_count, 200)
        df = None

        for attempt in range(1, max_retries + 1):
            try:
                res = pyupbit.get_ohlcv(ticker, interval=interval, count=batch_size, to=to)
                if res is not None and not res.empty:
                    df = res
                    break
                print(
                    f"[경고] {ticker} ({interval}) 빈 응답 "
                    f"(시도 {attempt}/{max_retries}, to={to})"
                )
            except Exception as e:
                print(
                    f"[경고] {ticker} ({interval}) 조회 오류 "
                    f"(시도 {attempt}/{max_retries}, to={to}): {e}"
                )

            if attempt < max_retries:
                time.sleep(retry_delay)

        if df is None or df.empty:
            print(f"[중단] {ticker} ({interval}) 중간 데이터 조회 최종 실패로 수집을 중단합니다.")
            return None

        dfs.append(df)
        combined = pd.concat(dfs)
        combined = combined[~combined.index.duplicated(keep="last")]
        new_seen_count = len(combined)
        added_count = new_seen_count - seen_count

        print(
            f"[배치 {batch_num}] 요청 to(UTC)={to or '최신'} | "
            f"수신={len(df)}개 ({df.index.min()} ~ {df.index.max()}) | "
            f"신규추가={added_count}개 | 누적고유={new_seen_count}개"
        )

        # 더 이상 새로운 과거 캔들이 추가되지 않으면 종료
        if added_count == 0:
            print(
                f"[안내] {ticker} ({interval}) 추가 과거 데이터 없음 "
                f"(최종 {new_seen_count}개)"
            )
            break

        seen_count = new_seen_count

        # pyupbit 인덱스는 KST(+9), 업비트 API `to` 파라미터는 UTC 기준이므로 9시간 빼서 전달
        oldest_ts = combined.index.min()
        next_to = (oldest_ts - pd.Timedelta(hours=9)).strftime("%Y-%m-%d %H:%M:%S")
        if next_to == last_to:
            print(f"[안내] {ticker} ({interval}) 동일한 조회 경계 도달(to={next_to}), 종료합니다.")
            break
        last_to = next_to
        to = next_to

        if len(df) < batch_size:
            print(
                f"[안내] {ticker} ({interval}) 과거 데이터 소진 "
                f"(요청 {batch_size}개 중 {len(df)}개 수신)"
            )
            break

        time.sleep(0.15)

    if not dfs:
        return None

    result = pd.concat(dfs)
    result = result[~result.index.duplicated(keep="last")]
    result.sort_index(inplace=True)

    # 요청한 count보다 초과 수신 시 최신 count개만 유지
    if len(result) > count:
        result = result.iloc[-count:]

    if len(result) < count:
        print(f"[경고] {ticker} ({interval}) 요청: {count}개 / 실제 수집: {len(result)}개")

    return result


def save_ohlcv_csv(
    ticker: str,
    interval: str = "minute5",
    count: int = 1000,
    save_dir: str | Path = DEFAULT_DATA_DIR,
) -> str | None:
    """
    수집한 캔들 데이터를 data/ 폴더에 CSV로 저장하고 무결성 검증 결과를 출력합니다.
    """
    target_dir = Path(save_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    df = fetch_ohlcv_bulk(ticker, interval=interval, count=count)
    if df is None or df.empty:
        print(f"[실패] {ticker} ({interval}) 불완전하거나 빈 데이터이므로 저장하지 않습니다.")
        return None

    report = validate_ohlcv(df, interval=interval)
    filename = f"{ticker}_{interval}.csv"
    filepath = target_dir / filename
    df.to_csv(filepath, encoding="utf-8")

    print(
        f"[저장 완료] {filepath} ({report['count']}개 캔들)\n"
        f"[검증 리포트] 기간: {report['start']} ~ {report['end']} | "
        f"중복: {report['duplicates']}개 | 결측: {report['missing']}개"
    )
    return str(filepath)


if __name__ == "__main__":
    # 단독 실행 테스트: BTC 5분봉 1,000개(약 3.5일치) 수집 및 검증
    save_ohlcv_csv("KRW-BTC", interval="minute5", count=1000)