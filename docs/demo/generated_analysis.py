import pandas as pd

csv_path = r"data/raw/stock_daily.csv"

df = pd.read_csv(csv_path)
print("原始列名:", list(df.columns))
print("原始记录数:", len(df))

# 解析日期、转换收盘价为数值
df["date"] = pd.to_datetime(df["date"])
df["close"] = pd.to_numeric(df["close"], errors="coerce")

# 按日期升序排序
df = df.sort_values("date", ascending=True)

# 按日期去重，保留最后一条
df = df.drop_duplicates(subset="date", keep="last")

# 取最后120条作为复核窗口
window = df.tail(120).copy()

# 计算指标
ma5 = window["close"].rolling(5).mean().iloc[-1]
ma20 = window["close"].rolling(20).mean().iloc[-1]
daily_return = window["close"].pct_change(fill_method=None) * 100
last_daily_return = daily_return.iloc[-1]
max_close = window["close"].max()
min_close = window["close"].min()
record_count = len(window)
last_date = window["date"].iloc[-1]
last_close = window["close"].iloc[-1]

print("===== 复核结果 =====")
print("窗口记录数:", record_count)
print("最后日期:", last_date)
print("最后收盘价:", last_close)
print("最后一条 MA5:", ma5)
print("最后一条 MA20:", ma20)
print("最后一条日收益率(%):", last_daily_return)
print("窗口最高收盘价:", max_close)
print("窗口最低收盘价:", min_close)

record_count, last_date, last_close, ma5, ma20, last_daily_return, max_close, min_close