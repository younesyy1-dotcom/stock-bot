import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# قناة التنبيهات في ntfy
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "YOUNES17")
NTFY_URL = f"https://ntfy.sh/{NTFY_TOPIC}"

# ملف لتخزين الأسهم المرسلة حتى لا يتكرر التنبيه لنفس السهم
SENT_FILE = "sent_tickers.txt"

def send_ntfy(title, message, priority="high", tags="chart_with_upwards_trend,rocket"):
    try:
        headers = {
            "Title": title.encode("utf-8"),
            "Priority": priority,
            "Tags": tags
        }
        requests.post(
            NTFY_URL,
            data=message.encode("utf-8"),
            headers=headers,
            timeout=10
        )
    except Exception as e:
        print(f"خطأ أثناء إرسال الإشعار إلى ntfy: {e}")

def get_us_stocks_under_10():
    """جلب الأسهم الأمريكية النشطة تحت 10 دولار"""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }
    url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=3000&exchange=NASDAQ|NYSE|AMEX"
    try:
        res = requests.get(url, headers=headers, timeout=15).json()
        rows = res['data']['table']['rows']
        tickers = []
        for r in rows:
            try:
                price = float(r['lastsale'].replace('$', '').replace(',', ''))
                vol = int(r['volume'].replace(',', ''))
                # السعر بين 0.50$ و 10$ وحجم تداول لا يقل عن 300 ألف سهم
                if 0.50 <= price <= 10.0 and vol >= 300000:
                    tickers.append(r['symbol'])
            except:
                continue
        return tickers
    except Exception as e:
        print(f"خطأ في جلب قائمة الأسهم: {e}")
        return []

def load_sent_tickers():
    if os.path.exists(SENT_FILE):
        with open(SENT_FILE, "r") as f:
            return set(f.read().splitlines())
    return set()

def save_sent_ticker(ticker):
    with open(SENT_FILE, "a") as f:
        f.write(f"{ticker}\n")

def analyze_stock(ticker):
    try:
        df = yf.download(ticker, period="2d", interval="5m", progress=False)
        if df.empty or len(df) < 25:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        close = df['Close']
        high = df['High']
        low = df['Low']
        volume = df['Volume']

        current_price = float(close.iloc[-1])
        if current_price > 10.0 or current_price < 0.5:
            return None

        # 1. بداية دخول سيولة: فوليوم الشمعة الحالية >= 3 أضعاف متوسط آخر 20 شمعة
        avg_vol = volume.iloc[-21:-1].mean()
        curr_vol = float(volume.iloc[-1])
        if avg_vol == 0 or curr_vol < (avg_vol * 3.0):
            return None

        # 2. دخول مضارب: السعر أعلى من EMA 9 و EMA 21 + اختراق أعلى قمة في آخر 10 شمعات
        ema9 = close.ewm(span=9, adjust=False).mean().iloc[-1]
        ema21 = close.ewm(span=21, adjust=False).mean().iloc[-1]
        recent_high = high.iloc[-11:-1].max()

        if not (current_price > ema9 and ema9 > ema21 and current_price > recent_high):
            return None

        # 3. حساب التذبذب ATR لتحديد الأهداف ووقف الخسارة
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])

        if np.isnan(atr) or atr == 0:
            atr = current_price * 0.03

        entry = round(current_price, 3)
        stop_loss = round(max(float(low.iloc[-3:].min()), entry - (1.5 * atr)), 3)
        risk = entry - stop_loss
        if risk <= 0:
            risk = entry * 0.03
            stop_loss = round(entry - risk, 3)

        target1 = round(entry + (risk * 1.5), 3)
        target2 = round(entry + (risk * 2.5), 3)
        target3 = round(entry + (risk * 4.0), 3)
        vol_ratio = round(curr_vol / avg_vol, 1)

        return {
            "ticker": ticker,
            "entry": entry,
            "t1": target1,
            "t2": target2,
            "t3": target3,
            "sl": stop_loss,
            "vol_ratio": vol_ratio
        }
    except Exception:
        return None

def main():
    sent = load_sent_tickers()
    tickers = get_us_stocks_under_10()
    print(f"عدد الأسهم تحت 10$ للفحص: {len(tickers)}")

    for ticker in tickers:
        if ticker in sent:
            continue
        result = analyze_stock(ticker)
        if result:
            title = f"دخول سيولة ومضارب: {result['ticker']}"
            body = (
                f"السهم: {result['ticker']}\n"
                f"تضخم السيولة: {result['vol_ratio']}x\n"
                f"سعر الدخول: ${result['entry']}\n"
                f"الهدف 1: ${result['t1']}\n"
                f"الهدف 2: ${result['t2']}\n"
                f"الهدف 3: ${result['t3']}\n"
                f"وقف الخسارة: ${result['sl']}"
            )
            send_ntfy(title=title, message=body)
            save_sent_ticker(ticker)

if __name__ == "__main__":
    main()
