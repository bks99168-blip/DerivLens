"""
DerivLens market-data layer (100% free sources).

Priority order:
  1. NSE public option-chain JSON (unofficial endpoint, needs browser-like headers + cookie warm-up)
  2. yfinance for index spot / India VIX / history
  3. DEMO chain (Black-Scholes generated) so the app never crashes - clearly labelled in the UI

NOTE: NSE does not publish a supported free API. The endpoint can change, rate-limit, or
block cloud IPs (Streamlit Cloud, AWS). Running locally from an Indian ISP works best.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

NSE_HOME = "https://www.nseindia.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_HOME + "/option-chain",
}
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}
YF_SPOT = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "SENSEX": "^BSESN", "INDIAVIX": "^INDIAVIX"}
DEFAULT_SPOT = {"NIFTY": 24500.0, "BANKNIFTY": 52500.0, "FINNIFTY": 24000.0, "MIDCPNIFTY": 12500.0}
STRIKE_STEP = {"NIFTY": 50, "BANKNIFTY": 100, "FINNIFTY": 50, "MIDCPNIFTY": 25}
# Lot sizes are revised by NSE periodically - treat these as editable defaults and verify.
DEFAULT_LOT = {"NIFTY": 75, "BANKNIFTY": 30, "FINNIFTY": 65, "MIDCPNIFTY": 120}

COLUMNS = [
    "strike", "expiry",
    "ce_oi", "ce_chg_oi", "ce_vol", "ce_iv", "ce_ltp", "ce_chg",
    "pe_oi", "pe_chg_oi", "pe_vol", "pe_iv", "pe_ltp", "pe_chg",
]


class NSEClient:
    """Tiny session wrapper that handles NSE's cookie warm-up."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._warm_ts = 0.0

    def _warm(self) -> None:
        if time.time() - self._warm_ts < 240:
            return
        self.session.get(NSE_HOME + "/option-chain", timeout=10)
        self._warm_ts = time.time()

    def option_chain(self, symbol: str) -> dict:
        self._warm()
        kind = "indices" if symbol in INDEX_SYMBOLS else "equities"
        url = f"{NSE_HOME}/api/option-chain-{kind}?symbol={symbol}"
        resp = self.session.get(url, timeout=12)
        if resp.status_code in (401, 403):  # cookie expired -> warm once more
            self._warm_ts = 0.0
            self._warm()
            resp = self.session.get(url, timeout=12)
        resp.raise_for_status()
        return resp.json()


def parse_chain(raw: dict) -> tuple[pd.DataFrame, float, list[str]]:
    rec = raw["records"]
    spot = float(rec.get("underlyingValue") or 0.0)
    rows = []
    for d in rec["data"]:
        ce, pe = d.get("CE") or {}, d.get("PE") or {}
        spot = spot or float(ce.get("underlyingValue") or pe.get("underlyingValue") or 0.0)
        rows.append({
            "strike": float(d["strikePrice"]), "expiry": d["expiryDate"],
            "ce_oi": ce.get("openInterest", 0), "ce_chg_oi": ce.get("changeinOpenInterest", 0),
            "ce_vol": ce.get("totalTradedVolume", 0), "ce_iv": ce.get("impliedVolatility", 0),
            "ce_ltp": ce.get("lastPrice", 0), "ce_chg": ce.get("change", 0),
            "pe_oi": pe.get("openInterest", 0), "pe_chg_oi": pe.get("changeinOpenInterest", 0),
            "pe_vol": pe.get("totalTradedVolume", 0), "pe_iv": pe.get("impliedVolatility", 0),
            "pe_ltp": pe.get("lastPrice", 0), "pe_chg": pe.get("change", 0),
        })
    df = pd.DataFrame(rows, columns=COLUMNS).fillna(0)
    expiries = list(rec.get("expiryDates") or sorted(df["expiry"].unique(), key=_exp_dt))
    return df, spot, expiries


def _exp_dt(s: str) -> datetime:
    return datetime.strptime(s, "%d-%b-%Y").replace(hour=15, minute=30)


def days_to_expiry(expiry: str) -> float:
    return max((_exp_dt(expiry) - datetime.now()).total_seconds() / 86400.0, 0.02)


def _bs(S, K, T, r, sig, call=True):
    sig = np.maximum(sig, 1e-4)
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    if call:
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def demo_chain(spot: float, step: float = 50, n: int = 28, base_iv: float = 0.15, seed: int = 7):
    """Synthetic but realistic-looking chain (skew + OI walls) for offline/demo mode."""
    rng = np.random.default_rng(seed)
    today = datetime.now()
    days_ahead = (3 - today.weekday()) % 7 or 7  # next Thursday
    expiries = [(today + timedelta(days=days_ahead + 7 * i)).strftime("%d-%b-%Y") for i in range(4)]
    atm = round(spot / step) * step
    strikes = atm + np.arange(-n, n + 1) * step
    rows = []
    for expiry in expiries:
        T = days_to_expiry(expiry) / 365.0
        for k in strikes:
            m = k / spot - 1.0
            iv = base_iv + 0.9 * m**2 - 0.10 * m + rng.normal(0, 0.002)
            c, p = float(_bs(spot, k, T, 0.065, iv, True)), float(_bs(spot, k, T, 0.065, iv, False))
            bell = np.exp(-((k - spot) / (spot * 0.045)) ** 2)
            wall = 1.8 if k % (step * 10) == 0 else 1.0
            rows.append({
                "strike": float(k), "expiry": expiry,
                "ce_oi": int(9e4 * bell * wall * (1.3 if k > spot else 0.7) * rng.uniform(.7, 1.3)),
                "ce_chg_oi": int(rng.normal(0, 8e3)), "ce_vol": int(4e5 * bell * rng.uniform(.5, 1.5)),
                "ce_iv": iv * 100, "ce_ltp": round(c, 2), "ce_chg": round(rng.normal(0, 3), 2),
                "pe_oi": int(9e4 * bell * wall * (1.3 if k < spot else 0.7) * rng.uniform(.7, 1.3)),
                "pe_chg_oi": int(rng.normal(0, 8e3)), "pe_vol": int(4e5 * bell * rng.uniform(.5, 1.5)),
                "pe_iv": iv * 100, "pe_ltp": round(p, 2), "pe_chg": round(rng.normal(0, 3), 2),
            })
    return pd.DataFrame(rows, columns=COLUMNS), expiries


def yf_last(ticker: str) -> tuple[float, float] | None:
    """(last close, % change) via yfinance, or None."""
    try:
        import yfinance as yf
        h = yf.Ticker(ticker).history(period="5d")["Close"].dropna()
        if len(h) < 2:
            return None
        return float(h.iloc[-1]), float((h.iloc[-1] / h.iloc[-2] - 1) * 100)
    except Exception:
        return None


def fallback_spot(symbol: str) -> float:
    q = yf_last(YF_SPOT.get(symbol, f"{symbol}.NS"))
    return q[0] if q else DEFAULT_SPOT.get(symbol, 1000.0)


def get_chain(symbol: str, client: NSEClient | None = None) -> dict:
    client = client or NSEClient()
    try:
        df, spot, expiries = parse_chain(client.option_chain(symbol))
        if df.empty or spot <= 0:
            raise ValueError("NSE returned an empty chain")
        return {"df": df, "spot": spot, "expiries": expiries, "source": "NSE LIVE", "ts": datetime.now(), "error": ""}
    except Exception as exc:  # network, JSON shape change, 403 block ...
        spot = fallback_spot(symbol)
        df, expiries = demo_chain(spot, STRIKE_STEP.get(symbol, max(round(spot * 0.004, -1), 5)))
        return {"df": df, "spot": spot, "expiries": expiries, "source": "DEMO DATA", "ts": datetime.now(), "error": str(exc)[:160]}


def index_tape() -> list[tuple[str, float, float]]:
    out = []
    for label, tk in [("NIFTY 50", "^NSEI"), ("BANK NIFTY", "^NSEBANK"), ("SENSEX", "^BSESN"),
                      ("INDIA VIX", "^INDIAVIX"), ("USD/INR", "INR=X"), ("BRENT", "BZ=F"), ("GOLD", "GC=F")]:
        q = yf_last(tk)
        if q:
            out.append((label, q[0], q[1]))
    return out


def vix_history() -> pd.Series:
    try:
        import yfinance as yf
        return yf.Ticker("^INDIAVIX").history(period="1y")["Close"].dropna()
    except Exception:
        return pd.Series(dtype=float)
