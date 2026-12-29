import time
import pyupbit


def check_volume_surge(ticker: str, ratio_threshold: float = 1.5):
    """
    특정 코인의 직전 마감 5분봉 거래량이 최근 20개 봉 평균 대비 급증했는지 확인
    """
    try:
        df = pyupbit.get_ohlcv(ticker, interval="minute5", count=30)
        if df is None or len(df) < 22:
            return None

        # 직전 마감 캔들(-2) 기준, 그 이전 20개(-22:-2) 평균 거래량 비교
        avg_volume = df["volume"].iloc[-22:-2].mean()
        prev_closed_volume = df["volume"].iloc[-2]
        current_price = df["close"].iloc[-1]

        if avg_volume <= 0:
            return None

        volume_ratio = prev_closed_volume / avg_volume

        if volume_ratio >= ratio_threshold:
            return {
                "ticker": ticker,
                "price": current_price,
                "volume_ratio": volume_ratio,
                "closed_vol": prev_closed_volume,
                "avg_vol": avg_volume,
            }
    except Exception as e:
        print(f"\n[에러] {ticker} 조회 실패: {e}")
    return None


def main():
    print("=" * 60)
    print("🔍 업비트 거래량 급증 코인 탐색기 시작 (V2.0)")
    print("=" * 60)

    tickers = pyupbit.get_tickers(fiat="KRW")
    target_tickers = tickers[:30]
    print(f"총 {len(tickers)}개 코인 중 {len(target_tickers)}개 탐색 시작...\n")

    surged_coins = []

    for i, ticker in enumerate(target_tickers, start=1):
        result = check_volume_surge(ticker, ratio_threshold=1.5)
        if result:
            surged_coins.append(result)
            print(
                f"🚀 [포착] {result['ticker']} | "
                f"현재가: {result['price']:,.0f}원 | "
                f"거래량: {result['volume_ratio']:.2f}배 급증!"
            )
        else:
            print(f"   [{i}/{len(target_tickers)}] {ticker} - 정상 범위", end="\r")

        # 업비트 API 제한 방지를 위해 여유 있게 대기
        time.sleep(0.12)

    print("\n" + "=" * 60)
    print(f"📊 탐색 완료! 거래량 급증 포착 코인: 총 {len(surged_coins)}개")
    print("=" * 60)

    # 배수 높은 순으로 정렬해서 출력
    surged_coins.sort(key=lambda x: x["volume_ratio"], reverse=True)
    for coin in surged_coins:
        print(
            f"• {coin['ticker']}: {coin['price']:,.0f}원 "
            f"(직전 5분봉 거래량 {coin['volume_ratio']:.2f}배)"
        )


if __name__ == "__main__":
    main()