"""
Explosion Scalper -> Telegram
نفس شروط مؤشر Explosion Scalper (TradingView) مترجمة لبايثون.
يبحث عن الأسهم الأمريكية الأقل من 10 دولار (الأكثر نشاط وارتفاع)
+ أي سهم في watchlist.txt، ويفحصها على فريم 5 دقائق (مع البري والأفتر ماركت)
ويرسل تنبيه دخول/خروج على تيليجرام عند إغلاق الشمعة.

التشغيل:
  python scanner.py          فحص مرة وحدة (GitHub Actions)
  python scanner.py --loop   يفحص كل 5 دقائق بدون توقف (على جهازك)
  python scanner.py --test   يرسل رسالة تجربة لتيليجرام
"""
import os
import sys
import json
import time
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ===== إعدادات المؤشر (نفس قيم TradingView) =====
VM = 2.0          # Vol x
TM = 2.0          # Stop ATR
RSI_MAX = 92.0    # RSI max
SQ_BARS = 30      # Squeeze bars
USE_SQ = True     # Squeeze filter
EXT = 3.0         # Max ATR from EMA20

SEND_EXIT = True  # خلها False إذا ما تبغى تنبيه الخروج
EARLY = True        # ⚡ دخول مبكر (شروط أخف، بدون شرط المتوسطات)
EARLY_VM = 1.5      # فوليوم الدخول المبكر: 1.5 ضعف المتوسط
EARLY_COOLDOWN = 60 # دقائق: ما يكرر المبكر لنفس السهم خلال ساعة
MIN_STOP_PCT = 1.5  # تجاهل الأسهم البطيئة: لازم مسافة الوقف 1.5% من السعر على الأقل

# ===== البحث عن الأسهم =====
MAX_PRICE = 10.0       # أعلى سعر
MIN_PRICE = 0.0        # أقل سعر
MIN_AVG_VOL = 100_000  # أقل متوسط فوليوم يومي (3 شهور) عشان يدخل البحث
MOVERS_MIN_VOL = 100_000  # الأسهم المتحركة اليوم: أقل فوليوم اليوم
MAX_PAGES = 12         # كل صفحة 250 سهم

INTERVAL = "5m"
PERIOD = "5d"
BAR = dt.timedelta(minutes=5)
ET = ZoneInfo("America/New_York")
HERE = os.path.dirname(os.path.abspath(__file__))
WL_FILE = os.path.join(HERE, "watchlist.txt")
STATE_FILE = os.path.join(HERE, "state.json")

TOKEN = os.environ.get("TG_TOKEN", "").strip()
CHAT = os.environ.get("TG_CHAT_ID", "").strip()
NTFY = os.environ.get("NTFY_TOPIC", "").strip()   # إشعارات تطبيق ntfy


# ===== دوال Pine =====
def _seeded(x, n, alpha):
    """ta.rma / ta.ema: تبدأ بمتوسط بسيط ثم تنعيم"""
    x = np.asarray(x, float)
    s = pd.Series(x).rolling(n).mean().to_numpy()
    out = np.full(len(x), np.nan)
    prev = np.nan
    for i in range(len(x)):
        if np.isnan(prev):
            prev = s[i]
        elif not np.isnan(x[i]):
            prev = alpha * x[i] + (1 - alpha) * prev
        out[i] = prev
    return out


def rma(x, n):
    return _seeded(x, n, 1.0 / n)


def ema(x, n):
    return _seeded(x, n, 2.0 / (n + 1))


def atr(h, l, c, n):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.where(np.isnan(pc), h - l,
                  np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)]))
    return rma(tr, n)


def rsi(c, n=14):
    ch = np.r_[np.nan, np.diff(c)]
    u = np.where(np.isnan(ch), np.nan, np.maximum(ch, 0))
    d = np.where(np.isnan(ch), np.nan, np.maximum(-ch, 0))
    ru, rd = rma(u, n), rma(d, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 - 100 / (1 + ru / rd)
    r = np.where(rd == 0, 100.0, r)
    r = np.where(ru == 0, 0.0, r)
    return np.where(np.isnan(ru) | np.isnan(rd), np.nan, r)


def barssince(cond):
    out = np.full(len(cond), np.nan)
    last = None
    for i, v in enumerate(cond):
        if v:
            last = i
        if last is not None:
            out[i] = i - last
    return out


def nz(x, v=0.0):
    return np.where(np.isnan(x), v, x)


def gt(a, b):
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(a, nan=-np.inf) > np.nan_to_num(b, nan=np.inf)


# ===== محرك المؤشر (eng) =====
def engine(df):
    o = df["Open"].to_numpy(float)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    v = nz(df["Volume"].to_numpy(float))
    n = len(c)

    a = atr(h, l, c, 14)
    e9, e20, e50 = ema(c, 9), ema(c, 20), ema(c, 50)
    r = rsi(c, 14)
    va = pd.Series(v).rolling(20).mean().to_numpy()
    mintick = 0.0001 if np.nanmedian(c) < 1 else 0.01
    rg = np.maximum(h - l, mintick)
    bw = 2 * pd.Series(c).rolling(20).std(ddof=0).to_numpy()
    at20 = atr(h, l, c, 20)
    with np.errstate(invalid="ignore"):
        sqb = nz(barssince(bw < 1.5 * at20), 999)
    sq = (not USE_SQ) | (sqb <= SQ_BARS)
    hh = np.r_[np.nan, pd.Series(h).rolling(20).max().to_numpy()[:-1]]
    pa = nz(np.r_[np.nan, a[:-1]])
    pe20 = nz(np.r_[np.nan, e20[:-1]])
    r1 = np.r_[np.nan, r[:-1]]

    c1 = gt(c, hh) & gt(v, va * VM)
    c2 = (rg > pa * 1.3) & ((c - l) / rg >= 0.7)
    c3 = gt(c, e50) & gt(e20, e50)
    c4 = (o - pe20) <= EXT * pa
    c5 = gt(r, 55) & gt(RSI_MAX, r)
    en = c1 & c2 & c3 & c4 & c5 & sq
    early = (gt(c, hh) & gt(v, va * EARLY_VM) & (rg > pa) & ((c - l) / rg >= 0.6)
             & gt(c, e20) & gt(RSI_MAX, r))

    uw = h - np.maximum(o, c)
    d1 = (uw >= rg / 2) & gt(v, va * 1.5)
    d2 = (c < o) & gt(v, va * VM)
    d3 = gt(r1, 75) & gt(r1, r)
    d4 = gt(e9, c)
    ds = d1.astype(int) + d2.astype(int) + d3.astype(int) + d4.astype(int)

    L = np.zeros(n, bool)
    X = np.zeros(n, bool)
    TR = np.full(n, np.nan)
    EP = np.full(n, np.nan)
    RK = np.full(n, np.nan)
    p, tr, ep, rk, hit = False, np.nan, np.nan, np.nan, 0
    for i in range(n):
        if p:
            if h[i] >= ep + 2 * rk:
                hit = 2
            elif h[i] >= ep + rk and hit < 1:
                hit = 1
            if hit > 0:
                tr = max(tr, ep)
            x = (c[i] < tr) or gt(e20[i:i + 1], c[i:i + 1])[0] or ds[i] >= 2
            if x:
                X[i] = True
                p = False
            else:
                tr = np.nanmax([tr, h[i] - a[i] * TM])
        elif en[i]:
            L[i] = True
            p, hit = True, 0
            ep, rk = c[i], a[i] * TM
            tr = c[i] - rk
        TR[i], EP[i], RK[i] = tr, ep, rk
    return L, X, TR, EP, RK, c, early, a, e20


# ===== تيليجرام =====
def fmt(x):
    if x is None or np.isnan(x):
        return "-"
    return f"{x:.4f}" if x < 1 else f"{x:.3f}"


def send_ntfy(text):
    title, _, body = text.partition("\n")
    msg = {"topic": NTFY, "title": title, "message": body,
           "priority": 5 if "دخول" in title else 3}
    if "https://" in body:
        url = body.rsplit("\n", 1)[-1].strip()
        msg["click"] = url
        msg["actions"] = [{"action": "view", "label": "📈 افتح الشارت",
                           "url": url, "clear": False}]
    for _ in range(3):
        try:
            res = requests.post("https://ntfy.sh/", json=msg, timeout=20)
            if res.ok:
                return
            print("ntfy error:", res.text)
        except Exception as e:
            print("ntfy error:", e)
        time.sleep(2)


def send_telegram(text):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    for _ in range(3):
        try:
            res = requests.post(url, data={"chat_id": CHAT, "text": text,
                                           "disable_web_page_preview": True},
                                timeout=20)
            if res.ok:
                return
            print("telegram error:", res.text)
        except Exception as e:
            print("telegram error:", e)
        time.sleep(2)


def send(text):
    if NTFY:
        send_ntfy(text)
    if TOKEN and CHAT:
        send_telegram(text)
    if not NTFY and not (TOKEN and CHAT):
        print("[no notify config]\n" + text)


# ===== الفحص =====
def load_watchlist():
    out = []
    if not os.path.exists(WL_FILE):
        return out
    with open(WL_FILE, encoding="utf-8") as f:
        for line in f:
            t = line.split("#")[0].strip().upper()
            if t and t not in out:
                out.append(t)
    return out


def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(s):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=0, sort_keys=True)


# عطل بورصة نيويورك (احتياط لو مكتبة holidays ما اشتغلت)
NYSE_HOLIDAYS = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}


def is_holiday(day):
    try:
        import holidays
        return day in holidays.financial_holidays("NYSE", years=day.year)
    except Exception:
        return day.isoformat() in NYSE_HOLIDAYS


def market_open(now_et):
    # يشتغل 24 ساعة، إلا السبت والأحد وعطل البورصة (بتوقيت نيويورك)
    day = now_et.date()
    return now_et.weekday() < 5 and not is_holiday(day)


def screen_universe():
    """كل الأسهم الأمريكية تحت MAX_PRICE (ناسداك/نيويورك/AMEX) مرتبة بالفوليوم"""
    import yfinance as yf
    from yfinance import EquityQuery as Q
    q = Q("and", [
        Q("eq", ["region", "us"]),
        Q("is-in", ["exchange", "NMS", "NYQ", "ASE", "NGM", "NCM", "PCX"]),
        Q("gt", ["intradayprice", MIN_PRICE]),
        Q("lt", ["intradayprice", MAX_PRICE]),
        Q("gt", ["avgdailyvol3m", MIN_AVG_VOL]),
    ])
    out = []
    for page in range(MAX_PAGES):
        try:
            res = yf.screen(q, sortField="avgdailyvol3m", sortAsc=False,
                            size=250, offset=page * 250)
        except Exception as e:
            print("screen error:", e)
            break
        rows = res.get("quotes", [])
        for row in rows:
            sym = row.get("symbol")
            if sym and sym not in out:
                out.append(sym)
        if len(rows) < 250:
            break
    return out


def screen_movers():
    """الأسهم اللي تتحرك اليوم (حتى لو طارت فوق 10 أو فوليومها العادي قليل)"""
    import yfinance as yf
    from yfinance import EquityQuery as Q
    q = Q("and", [
        Q("eq", ["region", "us"]),
        Q("is-in", ["exchange", "NMS", "NYQ", "ASE", "NGM", "NCM", "PCX"]),
        Q("gt", ["intradayprice", MIN_PRICE]),
        Q("lt", ["intradayprice", MAX_PRICE * 5]),
        Q("gt", ["dayvolume", MOVERS_MIN_VOL]),
    ])
    out = []
    for field in ("percentchange", "dayvolume"):
        try:
            res = yf.screen(q, sortField=field, sortAsc=False, size=250)
            for row in res.get("quotes", []):
                sym = row.get("symbol")
                if sym and sym not in out:
                    out.append(sym)
        except Exception as e:
            print("movers error:", e)
    return out


_UNIVERSE = {"t": 0, "list": []}


def universe():
    # القائمة الأساسية كل ساعة، والأسهم المتحركة كل فحص
    if time.time() - _UNIVERSE["t"] > 3600 or not _UNIVERSE["list"]:
        lst = screen_universe()
        if lst:
            _UNIVERSE["list"], _UNIVERSE["t"] = lst, time.time()
    out = list(_UNIVERSE["list"])
    movers = screen_movers()
    for t in movers:
        if t not in out:
            out.append(t)
    print("universe:", len(_UNIVERSE["list"]), "movers:", len(movers), "total:", len(out))
    return out


def download(tickers):
    import yfinance as yf
    frames = {}
    for k in range(0, len(tickers), 100):
        part = tickers[k:k + 100]
        try:
            d = yf.download(part, period=PERIOD, interval=INTERVAL, prepost=True,
                            group_by="ticker", auto_adjust=False, progress=False,
                            threads=True)
        except Exception as e:
            print("download error:", e)
            continue
        for t in part:
            try:
                frames[t] = d[t] if isinstance(d.columns, pd.MultiIndex) else d
            except KeyError:
                pass
    return frames


def scan():
    now = dt.datetime.now(dt.timezone.utc)
    tickers = universe()
    for t in load_watchlist():
        if t not in tickers:
            tickers.append(t)
    if not tickers:
        print("ما لقيت أسهم")
        return
    state = load_state()
    data = download(tickers)
    default_from = (now - dt.timedelta(minutes=12)).isoformat()
    sent = 0
    for t in tickers:
        if t not in data:
            continue
        df = data[t].dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 60:
            continue
        idx = df.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        closed = (idx + BAR) <= now          # الشموع المقفلة بس
        df, idx = df[closed], idx[closed]
        if len(df) < 60:
            continue
        L, X, TR, EP, RK, C, E, A, E20 = engine(df)
        since = pd.Timestamp(state.get(t, default_from))
        if since.tzinfo is None:
            since = since.tz_localize("UTC")
        for i in np.where(idx > since)[0]:
            when = idx[i].tz_convert(ET).strftime("%H:%M")
            chart = f"https://www.tradingview.com/chart/?symbol={t}"
            before = C[i - 1] if i > 0 else C[i]
            if not (MIN_PRICE < before < MAX_PRICE):
                continue
            if EARLY and E[i] and not L[i]:
                rk = A[i] * TM
                last_e = state.get(t + "|early")
                cool = (last_e is None or
                        idx[i] - pd.Timestamp(last_e) >= pd.Timedelta(minutes=EARLY_COOLDOWN))
                if rk / C[i] * 100 >= MIN_STOP_PCT and cool:
                    send(f"⚡ دخول مبكر {t}\n"
                         f"السعر: {fmt(C[i])}\n"
                         f"ه1: {fmt(C[i] + rk)}\n"
                         f"ه2: {fmt(C[i] + 2 * rk)}\n"
                         f"وقف: {fmt(C[i] - rk)}\n"
                         f"شمعة {when} نيويورك (5د)\n{chart}")
                    state[t + "|early"] = idx[i].tz_convert("UTC").isoformat()
                    state[t + "|eopen"] = float(C[i] - rk)   # وقف الدخول المبكر
                    sent += 1
            elif t + "|eopen" in state and not L[i]:
                # خروج الدخول المبكر: قفل تحت الوقف أو تحت متوسط 20
                if C[i] < state[t + "|eopen"] or C[i] < E20[i]:
                    if SEND_EXIT:
                        send(f"🔴 خروج {t} (من الدخول المبكر)\nالسعر: {fmt(C[i])}\n"
                             f"شمعة {when} نيويورك (5د)\n{chart}")
                        sent += 1
                    del state[t + "|eopen"]
            if L[i] and RK[i] / C[i] * 100 < MIN_STOP_PCT:
                continue   # سهم بطيء (حركته أقل من اللازم)
            if L[i]:
                send(f"🟢 دخول {t}\n"
                     f"السعر: {fmt(C[i])}\n"
                     f"ه1: {fmt(EP[i] + RK[i])}\n"
                     f"ه2: {fmt(EP[i] + 2 * RK[i])}\n"
                     f"وقف: {fmt(TR[i])}\n"
                     f"شمعة {when} نيويورك (5د)\n{chart}")
                state[t + "|open"] = idx[i].tz_convert("UTC").isoformat()
                state.pop(t + "|eopen", None)
                sent += 1
            elif X[i] and t + "|open" in state:
                del state[t + "|open"]
                if not SEND_EXIT:
                    continue
                send(f"🔴 خروج {t}\nالسعر: {fmt(C[i])}\n"
                     f"شمعة {when} نيويورك (5د)\n{chart}")
                sent += 1
        state[t] = idx[-1].tz_convert("UTC").isoformat()
    cutoff = (now - dt.timedelta(days=3)).isoformat()
    state = {k: v for k, v in state.items()
             if not isinstance(v, str) or v >= cutoff}
    save_state(state)
    print(f"{now:%H:%M} UTC  فحص {len(tickers)} سهم  أرسل {sent} تنبيه")


def main():
    args = sys.argv[1:]
    if "--test" in args:
        send("✅ بوت Explosion Scalper شغّال\nالتنبيهات توصلك هنا")
        return
    if (os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and os.environ.get("GITHUB_ACTOR") != "github-actions[bot]"):
        send("✅ البوت شغّال\nأي إشارة دخول بتوصلك هنا")
    if "--loop" in args:
        end = time.time() + float(os.environ.get("RUN_MINUTES", "0") or 0) * 60
        while True:
            if market_open(dt.datetime.now(ET)):
                try:
                    scan()
                except Exception as e:
                    print("error:", e)
            s = time.time()
            wait = 300 - (s % 300) + 20   # بعد إغلاق الشمعة بـ 20 ثانية
            if end and s + wait > end:
                return
            time.sleep(wait)
    if not market_open(dt.datetime.now(ET)) and os.environ.get("FORCE") != "1":
        print("holiday")
        return
    scan()


if __name__ == "__main__":
    main()
