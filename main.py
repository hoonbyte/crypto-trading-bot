import pyupbit

# 1. 업비트 KRW 마켓 전체 코인 목록 조회
tickers = pyupbit.get_tickers(fiat="KRW")
print(f"KRW 마켓 코인 수: {len(tickers)}개")
print("예시:", tickers[:10])

# 2. 현재가 조회 (비트코인 + 이더리움)
for ticker in ["KRW-BTC", "KRW-ETH"]:
    price = pyupbit.get_current_price(ticker)
    print(f"{ticker} 현재가: {price:,.0f}원")

# 3. BTC 5분봉 차트 데이터 100개 가져오기
df = pyupbit.get_ohlcv("KRW-BTC", interval="minute5", count=100)
print(df.tail())