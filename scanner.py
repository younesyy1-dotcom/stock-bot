import os
import time
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# قناة التنبيهات في ntfy
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "YOUNES17")
NTFY_URL = f"https://ntfy.sh/{NTFY_TOPIC}"

# ملف لتخزين العملات المرسلة لتجنب التكرار
SENT_FILE = "sent_crypto.txt"

# قائمة عملات رقمية نشطة (يمكنك إضافة أو حذف أي عملة بالصيغة SYMBOL-USD)
CRYPTO_PAIRS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD", "DOGE-USD",
    "ADA-USD", "AVAX-USD", "LINK-USD", "DOT-USD", "POL-USD", "SUI-USD",
    "APT-USD", "ARB-USD", "OP-USD", "INJ-USD", "TIA-USD", "SEI-USD",
    "NEAR-USD", "ATOM-USD", "FIL-USD", "LTC-USD", "BCH-USD", "TRX-USD",
    "PEPE-USD", "SHIB-USD", "WIF-USD", "BONK-USD", "RENDER-USD", "FET-USD"
]

def send_ntfy(title, message, priority="high", tags="rocket,chart_with_upwards_trend"):
    try:
        headers = {
            "Title": title.encode("utf-8"),
            "Priority": priority,
            "Tags": tags
        }
        r = requests.post(
            NTFY_URL,
            data=message.encode("utf-8"),
            headers=headers,
            timeout=15
        )
        print(f"ntfy status: {r.status_code} | {title}")
    except Exception as e:
        print(f"خطأ أثناء إرسال الإشعار إلى ntfy: {e}")

def load_sent_symbols():
    if os.path.exists(SENT_FILE):
        with open(SENT_FILE, "r", encoding="utf-8") as f:
            return set(line.strip() for line in f if line.strip())
    return set()

def save_sent_symbol(symbol):
    with open(SENT_FILE, "a", encoding="utf-8") as f:
        f.write(f"{symbol}\n")

def format_price(val):
    """تنسيق السعر ليتناسب مع العملات ذات الأسعار الصغيرة جداً أو المتوسطة"""
    if val < 0.01:
        return f"{val:.6f}".rstrip("0").rstrip(".")
    if val < 1:
        return f"{val:.4f}".rstrip("0").rstrip(".")
    return f"{val:.2f}"

def analyze_crypto(symbol):
    try:
        df = yf.download(symbol, period="2d", interval="5m", progress=False, threads=False)
        if df is None or df.empty or len(df) < 25:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        close = df["Close"].dropna()
        high = df["High"].dropna()
        low = df["Low"].dropna()
        volume = df["Volume"].dropna()

        if len(close) < 25 or len(volume) < 25:
            return None

        current_price = float(close.iloc[-1])
        if current_price <= 0:
            return None

        # 1. بداية دخول سيولة: فوليوم الشمعة الحالية >= 2.2 ضعف متوسط آخر 20 شمعة
        avg_vol = float(volume.iloc[-21:-1].mean())
        curr_vol = float(volume.iloc[-1])
        if avg_vol <= 0 or curr_vol < (avg_vol * 2.2):
            return None

        # 2. دخول مضارب: السعر أعلى من EMA 9 و EMA 21 + اختراق قمة آخر 8 شمعات
        ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
        ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
        recent_high = float(high.iloc[-9:-1].max())

        if not (current_price > ema9 and ema9 > ema21 and current_price > recent_high):
            return None

        # 3. حساب ATR لتحديد الأهداف ووقف الخسارة
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])

        if np.isnan(atr) or atr <= 0:
            atr = current_price * 0.03

        entry = current_price
        stop_loss = max(float(low.iloc[-3:].min()), entry - (1.5 * atr))
        risk = entry - stop_loss
        if risk <= 0:
            risk = entry * 0.03
            stop_loss = entry - risk

        target1 = entry + (risk * 1.5)
        target2 = entry + (risk * 2.5)
        target3 = entry + (risk * 4.0)
        vol_ratio = round(curr_vol / avg_vol, 1)

        return {
            "symbol": symbol,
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
    sent = load_sent_symbols()
    print(f"عدد العملات للفحص: {len(CRYPTO_PAIRS)}")

    signals_found = 0
    for i, symbol in enumerate(CRYPTO_PAIRS):
        if symbol in sent:
            continue
        res = analyze_crypto(symbol)
        if res:
            signals_found += 1
            title = f"سيولة ومضارب رقمية: {res['symbol']}"
            body = (
                f"العملة: {res['symbol']}\n"
                f"تضخم السيولة: {res['vol_ratio']}x\n"
                f"سعر الدخول: ${format_price(res['entry'])}\n"
                f"الهدف 1: ${format_price(res['t1'])}\n"
                f"الهدف 2: ${format_price(res['t2'])}\n"
                f"الهدف 3: ${format_price(res['t3'])}\n"
                f"وقف الخسارة: ${format_price(res['sl'])}"
            )
            send_ntfy(title=title, message=body)
            save_sent_symbol(symbol)

        if (i + 1) % 10 == 0:
            time.sleep(1.0)

    print(f"انتهى الفحص. الإشارات المرسلة: {signals_found}")

if __name__ == "__main__":
    main()
