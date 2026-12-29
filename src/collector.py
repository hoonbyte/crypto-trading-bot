import os
import time
import pyupbit
import pandas as pd


def fetch_ohlcv_bulk(ticker: str, interval: str = "minute5", count: int = 1000) -> pd.DataFrame | None:
    """
    업비트 API에서 200개 제한을 넘어 지정한 count만큼 과거 캔들을 이어 붙여 수집합니다.
    """
    dfs = []
    remaining = count
    to = None

    while remaining > 0:
        batch_size = min(remaining, 200)
        df = pyupbit.get_ohlcv(ticker, interval=interval, count=batch_size, to=to)

        if df is None or df.empty:
            break

        dfs.append(df)
        remaining -= len(df)
        to = df.index[0]

        if len(df) < batch_size:
            break

        time.sleep(0.15)

    if not dfs:
        return None

    result = pd.concat(dfs)
    result = result[~result.index.duplicated(keep="last")]
    result.sort_index(inplace=True)
    return result


def save_ohlcv_csv(ticker: str, interval: str = "minute5", count: int = 1000, save_dir: str = "data") -> str | None:
    """
    수집한 캔들 데이터를 data/ 폴더에 CSV로 저장하고 파일 경로를 반환합니다.
    """
    os.makedirs(save_dir, exist_ok=True)
    df = fetch_ohlcv_bulk(ticker, interval=interval, count=count)

    if df is None or df.empty:
        print(f"[실패] {ticker} ({interval}) 데이터를 가져오지 못했습니다.")
        return None

    filename = f"{ticker}_{interval}.csv"
    filepath = os.path.join(save_dir, filename)
    df.to_csv(filepath, encoding="utf-8")
    print(f"[저장 완료] {filepath} ({len(df)}개 캔들)")
    return filepath


if __name__ == "__main__":
    # 단독 실행 테스트: BTC 5분봉 1,000개(약 3.5일치) 수집
    save_ohlcv_csv("KRW-BTC", interval="minute5", count=1000)