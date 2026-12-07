"""Options-chain analytics for DerivLens (pure pandas/numpy, no Streamlit dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def atm_strike(df: pd.DataFrame, spot: float) -> float:
    return float(df.loc[(df["strike"] - spot).abs().idxmin(), "strike"])


def strike_step(df: pd.DataFrame) -> float:
    d = np.diff(np.sort(df["strike"].unique()))
    return float(np.median(d)) if len(d) else 1.0


def pcr_oi(df: pd.DataFrame) -> float:
    return float(df["pe_oi"].sum() / max(df["ce_oi"].sum(), 1))


def pcr_volume(df: pd.DataFrame) -> float:
    return float(df["pe_vol"].sum() / max(df["ce_vol"].sum(), 1))


def pain_curve(df: pd.DataFrame) -> pd.Series:
    """Total option-writer payout if expiry settles at each strike."""
    k = df["strike"].to_numpy()
    ce, pe = df["ce_oi"].to_numpy(), df["pe_oi"].to_numpy()
    pain = [(ce * np.maximum(x - k, 0)).sum() + (pe * np.maximum(k - x, 0)).sum() for x in k]
    return pd.Series(pain, index=k)


def max_pain(df: pd.DataFrame) -> float:
    return float(pain_curve(df).idxmin())


def oi_walls(df: pd.DataFrame, n: int = 3) -> dict:
    return {
        "resistance": df.nlargest(n, "ce_oi")[["strike", "ce_oi"]].reset_index(drop=True),
        "support": df.nlargest(n, "pe_oi")[["strike", "pe_oi"]].reset_index(drop=True),
    }


def atm_iv(df: pd.DataFrame, spot: float) -> float:
    row = df.loc[(df["strike"] - spot).abs().idxmin()]
    ivs = [v for v in (row["ce_iv"], row["pe_iv"]) if v > 0]
    return float(np.mean(ivs)) if ivs else 0.0


def expected_move(df: pd.DataFrame, spot: float) -> dict:
    """Market-implied move = ATM straddle premium."""
    row = df.loc[(df["strike"] - spot).abs().idxmin()]
    straddle = float(row["ce_ltp"] + row["pe_ltp"])
    return {"strike": float(row["strike"]), "straddle": straddle,
            "upper": spot + straddle, "lower": spot - straddle, "pct": straddle / spot * 100}


def gamma_exposure(df: pd.DataFrame, spot: float, T: float, lot: int, r: float = 0.065):
    """
    Dealer gamma exposure per 1% spot move. Convention: dealers long calls / short puts,
    so call GEX is positive and put GEX is negative. A heuristic, not ground truth.
    Returns (df_with_gex, net_gex, flip_strike_or_None).
    """
    out = df.copy()
    iv = out[["ce_iv", "pe_iv"]].replace(0, np.nan).mean(axis=1).fillna(15.0).to_numpy() / 100.0
    T = max(T, 1e-4)
    d1 = (np.log(spot / out["strike"].to_numpy()) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    gamma = norm.pdf(d1) / (spot * iv * np.sqrt(T))
    scale = lot * spot**2 * 0.01
    out["gamma"] = gamma
    out["call_gex"] = gamma * out["ce_oi"].to_numpy() * scale
    out["put_gex"] = -gamma * out["pe_oi"].to_numpy() * scale
    out["net_gex"] = out["call_gex"] + out["put_gex"]
    cum = out.sort_values("strike")["net_gex"].cumsum().to_numpy()
    strikes = out.sort_values("strike")["strike"].to_numpy()
    flips = np.where(np.diff(np.sign(cum)) != 0)[0]
    flip = float(strikes[flips[0] + 1]) if len(flips) else None
    return out, float(out["net_gex"].sum()), flip


def iv_percentile(current: float, history: pd.Series) -> tuple[float, float]:
    """(IV rank, IV percentile) of `current` vs 1y history."""
    if history is None or len(history) < 20:
        return float("nan"), float("nan")
    lo, hi = float(history.min()), float(history.max())
    rank = (current - lo) / (hi - lo) * 100 if hi > lo else 50.0
    pct = float((history < current).mean() * 100)
    return rank, pct


def sentiment_score(df: pd.DataFrame) -> float:
    """-100 (bearish) .. +100 (bullish) blend of PCR(OI), PCR(volume) and fresh-OI build-up."""
    pcr = np.clip((pcr_oi(df) - 1.0) * 100, -100, 100)
    pcv = np.clip((pcr_volume(df) - 1.0) * 100, -100, 100)
    ce_c, pe_c = df["ce_chg_oi"].sum(), df["pe_chg_oi"].sum()
    flow = np.clip((pe_c - ce_c) / max(abs(pe_c) + abs(ce_c), 1) * 100, -100, 100)
    return float(0.4 * pcr + 0.2 * pcv + 0.4 * flow)


def insights(df, spot, T, lot) -> list[str]:
    em, mp, w = expected_move(df, spot), max_pain(df), oi_walls(df)
    _, net, flip = gamma_exposure(df, spot, T, lot)
    p = pcr_oi(df)
    lines = [
        f"Highest Call OI (resistance): {w['resistance'].loc[0, 'strike']:,.0f}  |  Highest Put OI (support): {w['support'].loc[0, 'strike']:,.0f}",
        f"Market-implied range to expiry: {em['lower']:,.0f} - {em['upper']:,.0f} (±{em['pct']:.2f}%)",
        f"Max pain {mp:,.0f} is {(mp - spot) / spot * 100:+.2f}% from spot",
        f"PCR {p:.2f}: " + ("put-heavy, supportive" if p > 1.2 else "call-heavy, capped" if p < 0.8 else "balanced positioning"),
        "Net GEX " + ("POSITIVE: dealer hedging dampens moves (range/mean-reversion bias)" if net > 0
                      else "NEGATIVE: dealer hedging amplifies moves (trend/volatility bias)"),
    ]
    if flip:
        lines.append(f"Approx. gamma flip level: {flip:,.0f}")
    return lines
