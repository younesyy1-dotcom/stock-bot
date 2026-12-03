import os
import sys
import json
import time
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

VM = 2.0
TM = 2.0
RSI_MAX = 92.0
SQ_BARS = 30
USE_SQ = True
EXT = 3.0

SEND_EXIT = True

MAX_PRICE = 10.0
MIN_PRICE = 0.0
MIN_AVG_VOL = 100_000
MAX_PAGES = 12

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


def _seeded(x, n, alpha):
    x = np.asarray(x, float)
    s = pd.Series(x).rolling(n).mean().to_numpy()
    out = np.full(len(x), np.nan)
    prev = np.nan
    for i in range(len(x)):
        if np.isnan(prev):
            prev = s[i]
        elif not np.isnan(x[i
