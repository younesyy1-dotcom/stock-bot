"""
بوت السيولة والانفجار
يلقط أول ما تدخل السيولة على سهم، وأول شمعة انفجار، ويرسل تنبيه على ntfy.

  💧 سيولة داخلة   : فوليوم الشمعة 3x متوسط السهم والسعر طالع، قبل الكسر
  🔥 بداية انفجار  : فوليوم 5x + طلوع 3% أو أكثر + كسر أعلى سعر آخر ساعة
  📦 نهاية التجميع : سهم تجمّع بهدوء 3 ساعات (شراء أكثر من بيع) وبدأ يطلع منها
  🎯 رادار الشمعة  : نفس مؤشر Early Candle Ignition Radar (تجميع ضيق + فوليوم + بداية كسر)
  🚀 تحرّك         : أي سهم يطلع 3% أو أكثر خلال 15 دقيقة
  🔴 خروج          : بس للأسهم اللي جاك عليها 🔥 أو 📦، لو قفلت تحت الوقف

يفحص كل الأسهم كل 5 دقائق، والأسهم الساخنة كل دقيقة (قبل ما تقفل الشمعة).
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

# ===== الإعدادات =====
MAX_PRICE = 10.0        # أعلى سعر
MIN_PRICE = 0.0         # أقل سعر
MIN_AVG_VOL = 100_000   # أقل متوسط فوليوم يومي عشان يدخل البحث
MOVERS_MIN_VOL = 50_000 # الأسهم المتحركة اليوم: أقل فوليوم اليوم
MAX_PAGES = 12          # كل صفحة 250 سهم

LIQ_RVOL = 3.0          # 💧 فوليوم الشمعة كم ضعف متوسط السهم
LIQ_UP = 1.0            # 💧 أقل طلوع للشمعة %
BOOM_RVOL = 5.0         # 🔥 فوليوم الشمعة كم ضعف متوسط السهم
BOOM_UP = 3.0           # 🔥 أقل طلوع للشمعة %
LOOKBACK = 12           # 🔥 لازم يكسر أعلى سعر في آخر 12 شمعة (ساعة)
CLOSE_POS = 0.6         # الشمعة تقفل في أعلى 40% منها (بدون ذيل كبير)
COOLDOWN_H = 3          # ما يتكرر نفس التنبيه لنفس السهم خلال 3 ساعات
ACC = True              # 📦 نهاية التجميع
ACC_BARS = 36           # 📦 طول التجميع (36 شمعة = 3 ساعات)
ACC_WIDTH = 8.0         # 📦 عرض منطقة التجميع ما يتعدى 8 أضعاف متوسط حجم الشمعة
ACC_RATIO = 1.2         # 📦 فوليوم الشموع الخضراء أكبر من الحمراء بـ20% (شراء هادي)
ACC_RVOL = 2.0          # 📦 فوليوم شمعة الكسر ضعف المتوسط
RADAR = True            # 🎯 رادار بداية الشمعة (نفس مؤشر Early Candle Ignition Radar)
R_LEN = 12              # طول نطاق التجميع السابق
R_MAX_RANGE = 2.8       # أقصى اتساع لنطاق التجميع % (المؤشر يضربه في 1.35)
R_VOL_LEN = 20          # فترة متوسط الفوليوم
R_VOL_MULT = 1.5        # مضاعف بداية الفوليوم
R_MAX_LIVE = 2.2        # أقصى امتداد للشمعة في بدايتها %
R_STOP = 1.5            # وقف الخسارة %
R_COOLDOWN_MIN = 30     # ما يعيد الرادار لنفس السهم خلال 30 دقيقة
REV = True              # 🔄 ارتداد من قاع بطلب قوي
REV_DROP = 8.0          # كان نازل 8% أو أكثر آخر ساعتين
REV_RVOL = 3.0          # فوليوم شمعة الارتداد 3x
MOVE = True             # 🚀 أي سهم يتحرك
MOVE_PCT = 3.0          # 🚀 طلوع 3% أو أكثر خلال آخر 15 دقيقة (3 شموع)
MOVE_MIN_VOL = 5_000    # 🚀 أقل فوليوم للشمعة (عشان صفقة وحدة ما تحرّك السهم)
MOVE_AGAIN = 5.0        # 🚀 ما يعيد التنبيه لنفس السهم إلا لو طلع 5% زيادة فوق آخر تنبيه
SEND_EXIT = True
SEND_LIQ = True         # خلها False لو تبغى 🔥 بس

LIVE = True             # فحص لحظي للأسهم الساخنة
LIVE_EVERY = 60         # ثواني
HOT_MOVERS = 100        # كم سهم من أكثر الأسهم ارتفاعاً يدخل الفحص اللحظي

INTERVAL = "5m"
PERIOD = "5d"
BAR = dt.timedelta(minutes=5)
ET = ZoneInfo("America/New_York")
HERE = os.path.dirname(os.path.abspath(__file__))
WL_FILE = os.path.join(HERE, "watchlist.txt")
STATE_FILE = os.path.join(HERE, "state.json")

TOKEN = os.environ.get("TG_TOKEN", "").strip()
CHAT = os.environ.get("TG_CHAT_ID", "").strip()
NTFY = os.environ.get("NTFY_TOPIC", "").strip()


def fmt(x):
    if x is None or np.isnan(x):
        return "-"
    return f"{x:.4f}" if x < 1 else f"{x:.3f}"


def send_ntfy(text):
    title, _, body = text.partition("\n")
    msg = {"topic": NTFY, "title": title, "message": body,
           "priority": 5 if ("🔄" in title or "🎯" in title or "🔥" in title or "🔴" in title or "📦" in title or "🚀" in title) else 3}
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
            rows = [r.get("symbol") for r in res.get("quotes", []) if r.get("symbol")]
            if field == "percentchange":
                _HOT["movers"] = rows[:HOT_MOVERS]
            for sym in rows:
                if sym not in out:
                    out.append(sym)
        except Exception as e:
            print("movers error:", e)
    return out


_HOT = {"movers": []}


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
    return now_et.weekday() < 5 and not is_holiday(now_et.date())


# ===== الإشارة =====
def check(df, k):
    """يفحص الشمعة رقم k (ممكن تكون مفتوحة) ويرجع: 'boom' أو 'liq' أو None"""
    if k < LOOKBACK + 20:
        return None, {}
    o, h, l, c, v = (float(df[x].iloc[k]) for x in ("Open", "High", "Low", "Close", "Volume"))
    v = 0.0 if np.isnan(v) else v
    prev = df.iloc[k - 20:k]
    va = float(np.nanmedian(prev["Volume"].to_numpy(float)))
    va = max(va, 1.0)
    pc = float(df["Close"].iloc[k - 1])
    if not (MIN_PRICE < pc < MAX_PRICE) or c <= 0:
        return None, {}
    hi = float(df["High"].iloc[k - LOOKBACK:k].max())
    lo = float(df["Low"].iloc[k - LOOKBACK:k].min())
    rg = max(h - l, 1e-9)
    up = (c - min(o, pc)) / min(o, pc) * 100
    pos = (c - l) / rg
    info = {"c": c, "o": o, "l": l, "hi": hi, "lo": lo, "rvol": v / va, "up": up}
    if c > o and pos >= CLOSE_POS:
        if v >= va * BOOM_RVOL and up >= BOOM_UP and c > hi:
            return "boom", info
        if ACC and k >= ACC_BARS + 20:
            base = df.iloc[k - ACC_BARS:k]
            bo, bc = base["Open"].to_numpy(float), base["Close"].to_numpy(float)
            bv = np.nan_to_num(base["Volume"].to_numpy(float))
            bhi, blo = float(base["High"].max()), float(base["Low"].min())
            mr = float(np.nanmedian((base["High"] - base["Low"]).to_numpy(float)))
            upv, dnv = bv[bc > bo].sum(), bv[bc < bo].sum()
            tight = mr > 0 and (bhi - blo) <= ACC_WIDTH * mr
            buying = upv >= max(dnv, 1) * ACC_RATIO
            if tight and buying and c > bhi and v >= va * ACC_RVOL:
                info.update(hi=bhi, lo=blo)
                return "acc", info
        if v >= va * LIQ_RVOL and up >= LIQ_UP and c <= hi * 1.01:
            return "liq", info
    return None, info


def radar_check(df, k):
    """نسخة مطابقة لمؤشر Early Candle Ignition Radar"""
    if k < max(R_LEN, R_VOL_LEN) + 1:
        return None
    o, h, l, c = (float(df[x].iloc[k]) for x in ("Open", "High", "Low", "Close"))
    vol = np.nan_to_num(df["Volume"].to_numpy(float))
    v, v1 = vol[k], vol[k - 1]
    pc = float(df["Close"].iloc[k - 1])
    if not (MIN_PRICE < pc < MAX_PRICE):
        return None
    rh = float(df["High"].iloc[k - R_LEN:k].max())
    rl = float(df["Low"].iloc[k - R_LEN:k].min())
    width = (rh - rl) / max(rl, 1e-9) * 100
    in_sq = width <= R_MAX_RANGE * 1.35
    avg = float(vol[k - R_VOL_LEN + 1:k + 1].mean())        # ta.sma يشمل الشمعة الحالية
    vol_start = v >= avg * R_VOL_MULT and v > v1
    spread = (h - l) / max(l, 1e-9) * 100
    not_late = spread <= R_MAX_LIVE and c <= rh * 1.018
    brk = (h > rh or c > rh) and c > o
    if in_sq and vol_start and brk and not_late:
        return {"c": c, "rh": rh, "rl": rl}
    return None


def rev_check(df, k):
    if k < 30:
        return None
    o, h, l, c = (float(df[x].iloc[k]) for x in ("Open", "High", "Low", "Close"))
    v = float(np.nan_to_num(df["Volume"].iloc[k]))
    pc = float(df["Close"].iloc[k - 1]); po = float(df["Open"].iloc[k - 1])
    if not (MIN_PRICE < pc < MAX_PRICE) or c <= o:
        return None
    top = float(df["High"].iloc[k - 24:k].max())
    low = min(float(df["Low"].iloc[k - 3:k + 1].min()), l)
    drop = (top - low) / top * 100
    day_low = float(df["Low"].iloc[max(0, k - 78):k + 1].min())
    va = max(float(np.nanmedian(df["Volume"].iloc[k - 20:k].to_numpy(float))), 1.0)
    rg = max(h - l, 1e-9)
    strong = (c - l) / rg >= 0.6 or (pc < po and c > po)
    if drop >= REV_DROP and low <= day_low * 1.01 and v >= va * REV_RVOL and strong:
        return {"c": c, "low": low, "drop": drop, "rvol": v / va}
    return None


def move_check(df, k):
    """أي سهم طالع MOVE_PCT% أو أكثر خلال آخر 3 شموع"""
    if k < 23:
        return None
    c = float(df["Close"].iloc[k])
    v = float(np.nan_to_num(df["Volume"].iloc[k]))
    base = float(df["Close"].iloc[k - 3])
    pc = float(df["Close"].iloc[k - 1])
    if base <= 0 or not (MIN_PRICE < pc < MAX_PRICE) or v < MOVE_MIN_VOL:
        return None
    if c < float(df["Open"].iloc[k]) and c < pc:
        return None                     # الشمعة الحالية نازلة
    pct = (c - base) / base * 100
    if pct < MOVE_PCT:
        return None
    va = max(float(np.nanmedian(df["Volume"].iloc[k - 20:k].to_numpy(float))), 1.0)
    return {"c": c, "base": base, "pct": pct, "rvol": v / va}


def cool_ok(state, key, ts):
    last = state.get(key)
    return not last or ts - pd.Timestamp(last) >= pd.Timedelta(hours=COOLDOWN_H)


def chart(t):
    return f"https://www.tradingview.com/chart/?symbol={t}&interval=5"


def alert(state, t, kind, info, ts, live):
    when = ts.tz_convert(ET).strftime("%H:%M")
    tag = "⚠️ الشمعة للحين مفتوحة" if live else "شمعة مقفلة"
    c = info["c"]
    if kind == "boom":
        stop = max(info["l"], (info["o"] + c) / 2)   # نص جسم شمعة الانفجار
        risk = max(c - stop, c * 0.02)
        send(f"🔥 بداية انفجار {t}\n"
             f"السعر: {fmt(c)}  (+{info['up']:.1f}%)\n"
             f"الفوليوم: {info['rvol']:.0f}x المتوسط\n"
             f"ه1: {fmt(c + risk)} | ه2: {fmt(c + 2 * risk)}\n"
             f"وقف: {fmt(c - risk)}\n"
             f"{tag} {when} نيويورك\n{chart(t)}")
        state[t + "|boom"] = ts.tz_convert("UTC").isoformat()
        state[t + "|pos"] = {"stop": float(c - risk), "ts": ts.tz_convert("UTC").isoformat()}
    elif kind == "acc":
        stop = max(info["l"], info["lo"])
        risk = max(c - stop, c * 0.02)
        send(f"📦 نهاية التجميع {t}\n"
             f"السعر: {fmt(c)}  (+{info['up']:.1f}%)\n"
             f"تجمّع 3 ساعات بين {fmt(info['lo'])} و {fmt(info['hi'])} وكسرها\n"
             f"الفوليوم: {info['rvol']:.0f}x المتوسط\n"
             f"ه1: {fmt(c + risk)} | ه2: {fmt(c + 2 * risk)}\n"
             f"وقف: {fmt(c - risk)}\n"
             f"{tag} {when} نيويورك\n{chart(t)}")
        state[t + "|acc"] = ts.tz_convert("UTC").isoformat()
        state[t + "|pos"] = {"stop": float(c - risk), "ts": ts.tz_convert("UTC").isoformat()}
    else:
        send(f"💧 سيولة داخلة {t}\n"
             f"السعر: {fmt(c)}  (+{info['up']:.1f}%)\n"
             f"الفوليوم: {info['rvol']:.0f}x المتوسط\n"
             f"الكسر فوق: {fmt(info['hi'])}\n"
             f"{tag} {when} نيويورك\n{chart(t)}")
        state[t + "|liq"] = ts.tz_convert("UTC").isoformat()


def handle(state, t, df, k, ts, live, raw=None):
    if RADAR:
        r = radar_check(raw if raw is not None else df, k)
        last = state.get(t + "|radar")
        if r and (not last or ts - pd.Timestamp(last) >= pd.Timedelta(minutes=R_COOLDOWN_MIN)):
            c = r["c"]
            stop = c * (1 - R_STOP / 100)
            when = ts.tz_convert(ET).strftime("%H:%M")
            tag = "⚠️ الشمعة للحين مفتوحة" if live else "شمعة مقفلة"
            send(f"🎯 رادار: بداية شمعة انطلاق {t}\n"
                 f"دخول: {fmt(c)}\n"
                 f"هدف1: {fmt(c * 1.02)} | هدف2: {fmt(c * 1.04)}\n"
                 f"وقف: {fmt(stop)}\n"
                 f"سقف التجميع: {fmt(r['rh'])}\n"
                 f"{tag} {when} نيويورك\n{chart(t)}")
            state[t + "|radar"] = ts.tz_convert("UTC").isoformat()
            state[t + "|pos"] = {"stop": float(stop), "ts": ts.tz_convert("UTC").isoformat()}
            return 1
    kind, info = check(df, k)
    if REV and kind in (None, "liq"):
        r = rev_check(df, k)
        if r and cool_ok(state, t + "|rev", ts):
            c = r["c"]; stop = r["low"] * 0.995; risk = max(c - stop, c * 0.02)
            when = ts.tz_convert(ET).strftime("%H:%M")
            tag = "⚠️ الشمعة للحين مفتوحة" if live else "شمعة مقفلة"
            send(f"🔄 ارتداد {t}\n"
                 f"السعر: {fmt(c)}  (نزل {r['drop']:.0f}% ثم طلب قوي)\n"
                 f"الفوليوم: {r['rvol']:.0f}x المتوسط\n"
                 f"ه1: {fmt(c + risk)} | ه2: {fmt(c + 2 * risk)}\n"
                 f"وقف: {fmt(c - risk)}\n"
                 f"{tag} {when} نيويورك\n{chart(t)}")
            state[t + "|rev"] = ts.tz_convert("UTC").isoformat()
            state[t + "|pos"] = {"stop": float(c - risk), "ts": ts.tz_convert("UTC").isoformat()}
            return 1
    if kind == "boom" and cool_ok(state, t + "|boom", ts):
        alert(state, t, "boom", info, ts, live)
        return 1
    if kind == "acc" and cool_ok(state, t + "|acc", ts) and cool_ok(state, t + "|boom", ts):
        alert(state, t, "acc", info, ts, live)
        return 1
    if MOVE and kind in (None, "liq"):
        m = move_check(df, k)
        if m:
            last = state.get(t + "|move")
            if not last or m["c"] >= last[0] * (1 + MOVE_AGAIN / 100) \
                    or ts - pd.Timestamp(last[1]) >= pd.Timedelta(hours=COOLDOWN_H):
                when = ts.tz_convert(ET).strftime("%H:%M")
                tag = "⚠️ الشمعة للحين مفتوحة" if live else "شمعة مقفلة"
                send(f"🚀 تحرّك {t}  +{m['pct']:.1f}% في 15 دقيقة\n"
                     f"السعر: {fmt(m['c'])}  (كان {fmt(m['base'])})\n"
                     f"الفوليوم: {m['rvol']:.1f}x المتوسط\n"
                     f"{tag} {when} نيويورك\n{chart(t)}")
                state[t + "|move"] = [float(m["c"]), ts.tz_convert("UTC").isoformat()]
                return 1
    if kind == "liq" and SEND_LIQ and cool_ok(state, t + "|liq", ts) \
            and cool_ok(state, t + "|boom", ts):
        alert(state, t, "liq", info, ts, live)
        return 1
    return 0


def prep(df):
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if df.index.tz is None:
        df = df.tz_localize("UTC")
    return df


def scan():
    now = pd.Timestamp.now(tz="UTC")
    tickers = universe()
    for t in load_watchlist():
        if t not in tickers:
            tickers.append(t)
    if not tickers:
        print("no tickers")
        return
    state = load_state()
    data = download(tickers)
    since = now - pd.Timedelta(minutes=12)   # ما يرسل شموع قديمة أبداً
    sent = 0
    for t in tickers:
        if t not in data:
            continue
        df = prep(data[t])
        df = df[(df.index + BAR) <= now]        # الشموع المقفلة بس
        if len(df) < 40:
            continue
        for k in range(len(df)):
            ts = df.index[k]
            if ts <= since:
                continue
            last_done = state.get(t)
            if last_done and ts <= pd.Timestamp(last_done):
                continue
            # 🔴 خروج
            pos = state.get(t + "|pos")
            if pos and ts > pd.Timestamp(pos["ts"]) and float(df["Close"].iloc[k]) < pos["stop"]:
                if SEND_EXIT:
                    send(f"🔴 خروج {t}\nالسعر: {fmt(float(df['Close'].iloc[k]))}\n"
                         f"قفل تحت الوقف {fmt(pos['stop'])}\n{chart(t)}")
                    sent += 1
                state.pop(t + "|pos", None)
                continue
            sent += handle(state, t, df, k, ts, False)
        state[t] = df.index[-1].tz_convert("UTC").isoformat()
    cutoff = (now - pd.Timedelta(days=3)).isoformat()
    state = {k: v for k, v in state.items()
             if (v >= cutoff if isinstance(v, str) else
                 v[1] >= cutoff if isinstance(v, list) else v.get("ts", "") >= cutoff)}
    save_state(state)
    print(f"{now:%H:%M} UTC  scanned {len(tickers)}  sent {sent}")


def live_scan():
    now = pd.Timestamp.now(tz="UTC")
    state = load_state()
    hot = list(_HOT["movers"])
    for key, v in state.items():
        if key.endswith("|liq") and isinstance(v, str) and now - pd.Timestamp(v) < pd.Timedelta(hours=COOLDOWN_H):
            t = key.split("|")[0]
            if t not in hot:
                hot.append(t)
    if not hot:
        return
    data = download(hot)
    sent = 0
    for t in hot:
        if t not in data:
            continue
        df = prep(data[t])
        if len(df) < 40 or not (df.index[-1] + BAR > now):
            continue
        frac = max(0.2, min(1.0, (now - df.index[-1]) / BAR))
        dfx = df.copy()
        dfx.iloc[-1, dfx.columns.get_loc("Volume")] = float(np.nan_to_num(df["Volume"].iloc[-1])) / frac
        sent += handle(state, t, dfx, len(dfx) - 1, df.index[-1], True, raw=df)
    if sent:
        save_state(state)
    print(f"{now:%H:%M} UTC  live {len(hot)}  sent {sent}")


def main():
    args = sys.argv[1:]
    if "--test" in args or (os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
                            and os.environ.get("GITHUB_ACTOR") != "github-actions[bot]"):
        send("✅ بوت السيولة والانفجار شغّال\n🎯 رادار | 🔄 ارتداد | 🚀 تحرّك | 💧 سيولة | 📦 نهاية تجميع | 🔥 انفجار | 🔴 خروج")
        if "--test" in args:
            return
    if "--loop" in args:
        end = time.time() + float(os.environ.get("RUN_MINUTES", "0") or 0) * 60
        while True:
            if market_open(dt.datetime.now(ET)):
                try:
                    scan()
                except Exception as e:
                    print("error:", e)
            nxt = time.time() // 300 * 300 + 300 + 20
            if end and nxt > end:
                return
            while LIVE and market_open(dt.datetime.now(ET)) and time.time() + LIVE_EVERY < nxt - 30:
                time.sleep(LIVE_EVERY)
                try:
                    live_scan()
                except Exception as e:
                    print("live error:", e)
            time.sleep(max(0, nxt - time.time()))
    if not market_open(dt.datetime.now(ET)) and os.environ.get("FORCE") != "1":
        print("holiday")
        return
    scan()


if __name__ == "__main__":
    main()
