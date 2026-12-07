"""Page 00 - Live NSE/BSE Options Command Center + Split-Pane Chain & Strategy Builder."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import analytics as A
from modules.greeks import calculate_greeks
from modules.nse_data import (
    DEFAULT_LOT,
    NSEClient,
    days_to_expiry,
    get_chain,
    index_tape,
    vix_history,
)
from modules.pricing import black_scholes

UPGRADE_CSS = """
<style>
html { scroll-behavior: smooth; }
html, body, [class*="css"] { font-size: 18px; }
p, label, .stMarkdown, .stCaption { font-size: 1.15rem !important; }
.brand-title { font-size: 2.6rem !important; letter-spacing: 2px; }
.brand-subtitle { font-size: 0.98rem !important; }
.hero-kicker { font-size: 1.15rem !important; }
.hero-title { font-size: 4.2rem !important; line-height: 1.04 !important;
  background-size: 220% 220%; animation: gradientShift 7s ease infinite; }
.hero-desc { font-size: 1.3rem !important; }
.kpi-label { font-size: 1.02rem !important; }
.kpi-value { font-size: 2.55rem !important; white-space: nowrap; }
.kpi-badge { font-size: 0.92rem !important; }
.greek-val { font-size: 2.3rem !important; }
h2, .section-heading { font-size: 2.1rem !important; }

/* Custom Scrollbar */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #050811; }
::-webkit-scrollbar-thumb { background: linear-gradient(#00BBF9, #8B5CF6); border-radius: 8px; }

/* Drifting Market-Grid Background */
.stApp::before {
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: .45;
  background-image: linear-gradient(rgba(56,189,248,.05) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(56,189,248,.05) 1px, transparent 1px);
  background-size: 64px 64px; animation: gridDrift 28s linear infinite;
}
@keyframes gridDrift { to { background-position: 64px 64px; } }

/* Scrolling Ticker Tape */
.tape {
  overflow: hidden; border: 1px solid rgba(56,189,248,.32); border-radius: 14px;
  background: rgba(11,18,34,.92); margin-bottom: 16px;
}
.tape-track { display: flex; width: max-content; animation: tapeScroll 42s linear infinite; }
.tape:hover .tape-track { animation-play-state: paused; }
.tape-item {
  padding: 12px 24px; font-family: 'JetBrains Mono', monospace; font-size: 1.18rem; font-weight: 700;
  white-space: nowrap; border-right: 1px solid rgba(148,163,184,.16);
}
.tape-item .lbl { color: #94A3B8; margin-right: 10px; }
@keyframes tapeScroll { to { transform: translateX(-50%); } }

.src-pill {
  display: inline-flex; align-items: center; gap: 10px; padding: 7px 16px; border-radius: 999px;
  font-family: 'JetBrains Mono', monospace; font-weight: 800; font-size: 1.02rem; margin: 2px 0 12px 0;
}
.src-live { background: rgba(0,245,212,.12); border: 1px solid #00F5D4; color: #00F5D4; }
.src-demo { background: rgba(255,183,3,.12); border: 1px solid #FFB703; color: #FFB703; }

/* Dense Option Chain Table (Left Panel) */
.chain-wrap {
  max-height: 760px;
  overflow: auto;
  border-radius: 14px;
  border: 1px solid rgba(56, 189, 248, 0.28);
  background: rgba(11, 18, 34, 0.92);
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.65);
}
table.chain-tbl {
  width: 100%;
  border-collapse: collapse;
  font-family: 'JetBrains Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.92rem;
}
table.chain-tbl thead th {
  position: sticky;
  top: 0;
  z-index: 3;
  background: #0F172A;
  color: #38BDF8;
  font-weight: 800;
  font-size: 0.82rem;
  letter-spacing: 0.5px;
  padding: 10px 7px;
  border-bottom: 2px solid rgba(56, 189, 248, 0.4);
  text-align: right;
  white-space: nowrap;
}
table.chain-tbl thead th.strike-hdr {
  text-align: center;
  color: #FFB703;
  background: #131C31;
}
table.chain-tbl tbody tr {
  border-bottom: 1px solid rgba(148, 163, 184, 0.11);
  transition: background 0.15s ease;
}
table.chain-tbl tbody tr:hover {
  background: rgba(0, 187, 249, 0.14);
}
table.chain-tbl tbody tr.atm-row {
  background: rgba(255, 183, 3, 0.14) !important;
  border-top: 1.5px solid #FFB703;
  border-bottom: 1.5px solid #FFB703;
}
table.chain-tbl td {
  padding: 8px 7px;
  text-align: right;
  color: #E2E8F0;
  white-space: nowrap;
}
table.chain-tbl td.strike-col {
  text-align: center;
  font-weight: 800;
  color: #FFB703;
  background: rgba(15, 23, 42, 0.85);
}

/* Right Strategy Card */
.mini-kpi-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 10px;
  margin: 10px 0 14px 0;
}
.mini-kpi {
  background: rgba(11, 18, 34, 0.88);
  border: 1px solid rgba(56, 189, 248, 0.24);
  border-radius: 12px;
  padding: 12px 14px;
}
.mini-kpi-lbl {
  font-size: 0.84rem;
  font-weight: 700;
  color: #94A3B8;
  text-transform: uppercase;
}
.mini-kpi-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.38rem;
  font-weight: 800;
  margin-top: 3px;
}
@media (max-width: 900px) { .hero-title { font-size: 2.6rem !important; } }
</style>
"""

TOP_SYMBOLS = [
    "NIFTY",
    "BANKNIFTY",
    "FINNIFTY",
    "SENSEX",
    "MIDCPNIFTY",
    "RELIANCE",
    "HDFCBANK",
    "ICICIBANK",
    "INFY",
    "TCS",
    "SBIN",
]

EXTRA_LOT = {
    "NIFTY": 65,
    "BANKNIFTY": 30,
    "FINNIFTY": 60,
    "SENSEX": 20,
    "MIDCPNIFTY": 120,
}


@st.cache_resource
def _client() -> NSEClient:
    return NSEClient()


@st.cache_data(ttl=30, show_spinner=False)
def _chain(symbol: str) -> dict:
    try:
        res = get_chain(symbol, _client())
        if res is not None and not res.get("df", pd.DataFrame()).empty:
            return res
    except Exception as exc:
        err_msg = str(exc)
    else:
        err_msg = "Symbol feed returned empty dataframe."

    spot = 81500.0 if symbol == "SENSEX" else 24500.0
    step = 100.0 if symbol == "SENSEX" else 50.0
    strikes = np.arange(spot - 30 * step, spot + 31 * step, step)
    expiry = (pd.Timestamp.now() + pd.Timedelta(days=6)).strftime("%d-%b-%Y")
    T = 6.0 / 365.0
    rows = []
    rng = np.random.default_rng(42)
    for k in strikes:
        moneyness = abs(k - spot) / spot
        ce_iv = max(11.5, 14.5 + 110 * (moneyness**2) - 8 * ((k - spot) / spot))
        pe_iv = max(11.5, 15.2 + 120 * (moneyness**2) + 10 * ((k - spot) / spot))
        ce_ltp = black_scholes(spot, k, T, 0.065, ce_iv / 100.0, "call")
        pe_ltp = black_scholes(spot, k, T, 0.065, pe_iv / 100.0, "put")
        ce_oi = int(rng.integers(15000, 180000) * np.exp(-18 * moneyness))
        pe_oi = int(rng.integers(15000, 195000) * np.exp(-18 * moneyness))
        rows.append(
            {
                "expiry": expiry,
                "strike": float(k),
                "ce_oi": ce_oi,
                "ce_chg_oi": int(rng.integers(-12000, 25000)),
                "ce_iv": round(ce_iv, 2),
                "ce_ltp": round(ce_ltp, 2),
                "pe_ltp": round(pe_ltp, 2),
                "pe_iv": round(pe_iv, 2),
                "pe_chg_oi": int(rng.integers(-12000, 28000)),
                "pe_oi": pe_oi,
            }
        )
    return {
        "df": pd.DataFrame(rows),
        "spot": spot,
        "expiries": [expiry],
        "source": "SYNTHETIC FALLBACK",
        "ts": pd.Timestamp.now(),
        "error": err_msg,
    }


@st.cache_data(ttl=60, show_spinner=False)
def _tape() -> list:
    return index_tape()


@st.cache_data(ttl=3600, show_spinner=False)
def _vix_hist():
    return vix_history()


def _tape_html(items) -> str:
    cells = []
    for label, last, pct in items:
        col = "#00F5D4" if pct >= 0 else "#FF2A6D"
        arrow = "▲" if pct >= 0 else "▼"
        cells.append(
            f'<span class="tape-item"><span class="lbl">{label}</span>{last:,.2f} '
            f'<span style="color:{col};">{arrow} {pct:+.2f}%</span></span>'
        )
    body = "".join(cells)
    return f'<div class="tape"><div class="tape-track">{body}{body}</div></div>'


def _enrich_chain_with_greeks_and_quotes(win: pd.DataFrame, spot: float, T: float, r: float = 0.065) -> pd.DataFrame:
    enriched = win.copy()
    T_safe = max(T, 1e-4)

    ce_delta, ce_gamma, ce_theta, ce_vega = [], [], [], []
    pe_delta, pe_gamma, pe_theta, pe_vega = [], [], [], []
    ce_bid, ce_ask, pe_bid, pe_ask = [], [], [], []

    for _, row in enriched.iterrows():
        k = float(row["strike"])
        c_iv = float(row["ce_iv"]) / 100.0 if row["ce_iv"] > 0 else 0.16
        p_iv = float(row["pe_iv"]) / 100.0 if row["pe_iv"] > 0 else 0.16

        cg = calculate_greeks(spot, k, T_safe, r, c_iv, "call")
        pg = calculate_greeks(spot, k, T_safe, r, p_iv, "put")

        ce_delta.append(cg["Delta"])
        ce_gamma.append(cg["Gamma"])
        ce_theta.append(cg["Theta"])
        ce_vega.append(cg["Vega"])

        pe_delta.append(pg["Delta"])
        pe_gamma.append(pg["Gamma"])
        pe_theta.append(pg["Theta"])
        pe_vega.append(pg["Vega"])

        c_ltp = float(row["ce_ltp"])
        p_ltp = float(row["pe_ltp"])
        c_spr = max(0.05, round(c_ltp * 0.004, 2))
        p_spr = max(0.05, round(p_ltp * 0.004, 2))

        ce_bid.append(float(row["ce_bid"]) if "ce_bid" in row and pd.notna(row["ce_bid"]) else max(0.0, c_ltp - c_spr))
        ce_ask.append(float(row["ce_ask"]) if "ce_ask" in row and pd.notna(row["ce_ask"]) else c_ltp + c_spr)
        pe_bid.append(float(row["pe_bid"]) if "pe_bid" in row and pd.notna(row["pe_bid"]) else max(0.0, p_ltp - p_spr))
        pe_ask.append(float(row["pe_ask"]) if "pe_ask" in row and pd.notna(row["pe_ask"]) else p_ltp + p_spr)

    enriched["ce_delta"] = ce_delta
    enriched["ce_gamma"] = ce_gamma
    enriched["ce_theta"] = ce_theta
    enriched["ce_vega"] = ce_vega
    enriched["ce_bid"] = ce_bid
    enriched["ce_ask"] = ce_ask

    enriched["pe_delta"] = pe_delta
    enriched["pe_gamma"] = pe_gamma
    enriched["pe_theta"] = pe_theta
    enriched["pe_vega"] = pe_vega
    enriched["pe_bid"] = pe_bid
    enriched["pe_ask"] = pe_ask
    return enriched


def _full_chain_html(df_enr: pd.DataFrame, atm: float, show_all_greeks: bool = True) -> str:
    mx_c = max(df_enr["ce_oi"].max(), 1)
    mx_p = max(df_enr["pe_oi"].max(), 1)
    rows = []

    for _, r in df_enr.iterrows():
        pc = r["ce_oi"] / mx_c * 100
        pp = r["pe_oi"] / mx_p * 100
        is_atm = float(r["strike"]) == float(atm)
        cls = 'class="atm-row"' if is_atm else ""
        cc = "#00F5D4" if r["ce_chg_oi"] >= 0 else "#FF2A6D"
        pc2 = "#00F5D4" if r["pe_chg_oi"] >= 0 else "#FF2A6D"

        if show_all_greeks:
            ce_greek_cells = (
                f"<td style='color:#94A3B8;'>{r['ce_vega']:.2f}</td>"
                f"<td style='color:#FF2A6D;'>{r['ce_theta']:.2f}</td>"
                f"<td style='color:#94A3B8;'>{r['ce_gamma']:.4f}</td>"
                f"<td style='color:#38BDF8;'>{r['ce_delta']:+.2f}</td>"
            )
            pe_greek_cells = (
                f"<td style='color:#38BDF8;'>{r['pe_delta']:+.2f}</td>"
                f"<td style='color:#94A3B8;'>{r['pe_gamma']:.4f}</td>"
                f"<td style='color:#FF2A6D;'>{r['pe_theta']:.2f}</td>"
                f"<td style='color:#94A3B8;'>{r['pe_vega']:.2f}</td>"
            )
        else:
            ce_greek_cells = f"<td style='color:#38BDF8;'>{r['ce_delta']:+.2f}</td>"
            pe_greek_cells = f"<td style='color:#38BDF8;'>{r['pe_delta']:+.2f}</td>"

        rows.append(
            f"<tr {cls}>"
            f"<td style='background:linear-gradient(270deg,rgba(255,42,109,.35) {pc:.0f}%,transparent {pc:.0f}%)'>{r['ce_oi']:,.0f}</td>"
            f"<td style='color:{cc}'>{r['ce_chg_oi']:+,.0f}</td>"
            f"<td>{r['ce_iv']:.1f}%</td>"
            f"{ce_greek_cells}"
            f"<td style='color:#94A3B8;'>{r['ce_bid']:,.1f}/{r['ce_ask']:,.1f}</td>"
            f"<td style='color:#FF2A6D;font-weight:800;'>{r['ce_ltp']:,.2f}</td>"
            f"<td class='strike-col'>{r['strike']:,.0f}</td>"
            f"<td style='color:#00F5D4;font-weight:800;'>{r['pe_ltp']:,.2f}</td>"
            f"<td style='color:#94A3B8;'>{r['pe_bid']:,.1f}/{r['pe_ask']:,.1f}</td>"
            f"{pe_greek_cells}"
            f"<td>{r['pe_iv']:.1f}%</td>"
            f"<td style='color:{pc2}'>{r['pe_chg_oi']:+,.0f}</td>"
            f"<td style='background:linear-gradient(90deg,rgba(0,245,212,.32) {pp:.0f}%,transparent {pp:.0f}%)'>{r['pe_oi']:,.0f}</td>"
            f"</tr>"
        )

    if show_all_greeks:
        headers = [
            "CE OI", "CE ΔOI", "CE IV", "CE ν", "CE Θ", "CE Γ", "CE Δ", "CE Bid/Ask", "CE LTP",
            "STRIKE",
            "PE LTP", "PE Bid/Ask", "PE Δ", "PE Γ", "PE Θ", "PE ν", "PE IV", "PE ΔOI", "PE OI",
        ]
    else:
        headers = [
            "CE OI", "CE ΔOI", "CE IV", "CE Δ", "CE Bid/Ask", "CE LTP",
            "STRIKE",
            "PE LTP", "PE Bid/Ask", "PE Δ", "PE IV", "PE ΔOI", "PE OI",
        ]

    head_html = "".join(
        f"<th class='strike-hdr'>{h}</th>" if h == "STRIKE" else f"<th>{h}</th>"
        for h in headers
    )
    return f'<div class="chain-wrap"><table class="chain-tbl"><thead><tr>{head_html}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _render_strategy_panel(df: pd.DataFrame, spot: float, atm: float, step: float, T: float, lot: int, style_plotly_fig):
    st.markdown("### 🎯 Right Panel · Strategy Analyzer")

    strikes_avail = sorted(df["strike"].unique().tolist())
    if not strikes_avail:
        st.warning("No strikes available for strategy modeling.")
        return

    def _nearest_strike(target: float) -> float:
        return float(min(strikes_avail, key=lambda x: abs(x - target)))

    def _get_leg_premium(k_val: float, right: str) -> float:
        row = df[df["strike"] == k_val]
        if row.empty:
            return max(black_scholes(spot, k_val, max(T, 1e-4), 0.065, 0.16, right.lower()), 0.5)
        col = "ce_ltp" if right == "CE" else "pe_ltp"
        val = float(row[col].iloc[0])
        return val if val > 0 else max(black_scholes(spot, k_val, max(T, 1e-4), 0.065, 0.16, right.lower()), 0.5)

    preset = st.selectbox(
        "Strategy Template",
        [
            "Bull Call Spread",
            "Bear Put Spread",
            "Iron Condor (4-Leg)",
            "Long Straddle",
            "Short Strangle",
            "Custom 2-Leg Builder",
        ],
        key="lt_strat_preset",
    )

    legs = []
    if preset == "Bull Call Spread":
        k1 = _nearest_strike(atm)
        k2 = _nearest_strike(atm + 3 * step)
        legs = [
            {"side": "BUY", "right": "CE", "strike": k1, "lots": 1, "prem": _get_leg_premium(k1, "CE")},
            {"side": "SELL", "right": "CE", "strike": k2, "lots": 1, "prem": _get_leg_premium(k2, "CE")},
        ]
    elif preset == "Bear Put Spread":
        k1 = _nearest_strike(atm)
        k2 = _nearest_strike(atm - 3 * step)
        legs = [
            {"side": "BUY", "right": "PE", "strike": k1, "lots": 1, "prem": _get_leg_premium(k1, "PE")},
            {"side": "SELL", "right": "PE", "strike": k2, "lots": 1, "prem": _get_leg_premium(k2, "PE")},
        ]
    elif preset == "Iron Condor (4-Leg)":
        p_sell = _nearest_strike(atm - 3 * step)
        p_buy = _nearest_strike(atm - 6 * step)
        c_sell = _nearest_strike(atm + 3 * step)
        c_buy = _nearest_strike(atm + 6 * step)
        legs = [
            {"side": "BUY", "right": "PE", "strike": p_buy, "lots": 1, "prem": _get_leg_premium(p_buy, "PE")},
            {"side": "SELL", "right": "PE", "strike": p_sell, "lots": 1, "prem": _get_leg_premium(p_sell, "PE")},
            {"side": "SELL", "right": "CE", "strike": c_sell, "lots": 1, "prem": _get_leg_premium(c_sell, "CE")},
            {"side": "BUY", "right": "CE", "strike": c_buy, "lots": 1, "prem": _get_leg_premium(c_buy, "CE")},
        ]
    elif preset == "Long Straddle":
        k1 = _nearest_strike(atm)
        legs = [
            {"side": "BUY", "right": "CE", "strike": k1, "lots": 1, "prem": _get_leg_premium(k1, "CE")},
            {"side": "BUY", "right": "PE", "strike": k1, "lots": 1, "prem": _get_leg_premium(k1, "PE")},
        ]
    elif preset == "Short Strangle":
        k_pe = _nearest_strike(atm - 4 * step)
        k_ce = _nearest_strike(atm + 4 * step)
        legs = [
            {"side": "SELL", "right": "PE", "strike": k_pe, "lots": 1, "prem": _get_leg_premium(k_pe, "PE")},
            {"side": "SELL", "right": "CE", "strike": k_ce, "lots": 1, "prem": _get_leg_premium(k_ce, "CE")},
        ]
    else:
        c_l1, c_l2, c_l3 = st.columns([1, 1, 1.3])
        with c_l1:
            s1 = st.selectbox("Leg 1 Side", ["BUY", "SELL"], key="c_s1")
            s2 = st.selectbox("Leg 2 Side", ["SELL", "BUY"], key="c_s2")
        with c_l2:
            r1 = st.selectbox("Leg 1 Type", ["CE", "PE"], key="c_r1")
            r2 = st.selectbox("Leg 2 Type", ["CE", "PE"], key="c_r2")
        with c_l3:
            idx1 = strikes_avail.index(_nearest_strike(atm))
            idx2 = strikes_avail.index(_nearest_strike(atm + 3 * step))
            k1 = st.selectbox("Leg 1 Strike", strikes_avail, index=idx1, key="c_k1")
            k2 = st.selectbox("Leg 2 Strike", strikes_avail, index=idx2, key="c_k2")
        legs = [
            {"side": s1, "right": r1, "strike": float(k1), "lots": 1, "prem": _get_leg_premium(float(k1), r1)},
            {"side": s2, "right": r2, "strike": float(k2), "lots": 1, "prem": _get_leg_premium(float(k2), r2)},
        ]

    if preset != "Custom 2-Leg Builder":
        with st.expander("Customize Strikes / Lots", expanded=False):
            edited_legs = []
            for i, lg in enumerate(legs):
                ec1, ec2, ec3 = st.columns([1.1, 1.4, 1.0])
                with ec1:
                    st.markdown(f"**{lg['side']} {lg['right']}**")
                with ec2:
                    new_k = st.selectbox(
                        f"Strike #{i+1}",
                        strikes_avail,
                        index=strikes_avail.index(lg["strike"]),
                        key=f"ed_k_{preset}_{i}",
                        label_visibility="collapsed",
                    )
                with ec3:
                    new_l = st.number_input(
                        f"Lots #{i+1}",
                        min_value=1,
                        max_value=100,
                        value=lg["lots"],
                        key=f"ed_l_{preset}_{i}",
                        label_visibility="collapsed",
                    )
                edited_legs.append(
                    {
                        "side": lg["side"],
                        "right": lg["right"],
                        "strike": float(new_k),
                        "lots": int(new_l),
                        "prem": _get_leg_premium(float(new_k), lg["right"]),
                    }
                )
            legs = edited_legs

    min_k = min(lg["strike"] for lg in legs)
    max_k = max(lg["strike"] for lg in legs)
    low_s = min(spot, min_k) * 0.88
    high_s = max(spot, max_k) * 1.12
    s_grid = np.linspace(low_s, high_s, 320)

    expiry_pnl = np.zeros_like(s_grid)
    t0_pnl = np.zeros_like(s_grid)
    net_delta, net_theta, net_vega = 0.0, 0.0, 0.0
    T_safe = max(T, 1e-4)

    for lg in legs:
        sign = 1.0 if lg["side"] == "BUY" else -1.0
        qty = lg["lots"] * lot
        k_val = lg["strike"]
        prem = lg["prem"]
        opt_t = "call" if lg["right"] == "CE" else "put"

        if opt_t == "call":
            intrinsic = np.maximum(s_grid - k_val, 0.0)
        else:
            intrinsic = np.maximum(k_val - s_grid, 0.0)

        expiry_pnl += sign * (intrinsic - prem) * qty

        row_iv = df[df["strike"] == k_val]
        iv_col = "ce_iv" if opt_t == "call" else "pe_iv"
        iv_use = (float(row_iv[iv_col].iloc[0]) / 100.0) if (not row_iv.empty and row_iv[iv_col].iloc[0] > 0) else 0.16

        t0_vals = np.array([black_scholes(float(sv), k_val, T_safe, 0.065, iv_use, opt_t) for sv in s_grid])
        t0_pnl += sign * (t0_vals - prem) * qty

        g_leg = calculate_greeks(spot, k_val, T_safe, 0.065, iv_use, opt_t)
        net_delta += sign * g_leg["Delta"] * qty
        net_theta += sign * g_leg["Theta"] * qty
        net_vega += sign * g_leg["Vega"] * qty

    max_prof = float(np.max(expiry_pnl))
    min_loss = float(np.min(expiry_pnl))

    up_unbounded = (expiry_pnl[-1] - expiry_pnl[-2]) > 1e-3
    dn_unbounded = (expiry_pnl[0] - expiry_pnl[1]) < -1e-3

    max_prof_txt = "UNLIMITED" if up_unbounded else f"₹{max_prof:+,.0f}"
    max_loss_txt = "UNLIMITED" if dn_unbounded else f"₹{min_loss:+,.0f}"

    sign_changes = np.where(np.diff(np.sign(expiry_pnl)))[0]
    be_list = []
    for idx in sign_changes:
        x0, x1 = s_grid[idx], s_grid[idx + 1]
        y0, y1 = expiry_pnl[idx], expiry_pnl[idx + 1]
        be_val = x0 - y0 * (x1 - x0) / (y1 - y0) if abs(y1 - y0) > 1e-9 else x0
        be_list.append(f"{be_val:,.0f}")
    be_txt = " / ".join(be_list) if be_list else "None in range"

    st.markdown(
        f"""
        <div class="mini-kpi-grid">
            <div class="mini-kpi">
                <div class="mini-kpi-lbl">Max Profit</div>
                <div class="mini-kpi-val" style="color:#00F5D4;">{max_prof_txt}</div>
            </div>
            <div class="mini-kpi">
                <div class="mini-kpi-lbl">Max Loss</div>
                <div class="mini-kpi-val" style="color:#FF2A6D;">{max_loss_txt}</div>
            </div>
            <div class="mini-kpi">
                <div class="mini-kpi-lbl">Breakeven(s)</div>
                <div class="mini-kpi-val" style="color:#FFB703;">{be_txt}</div>
            </div>
            <div class="mini-kpi">
                <div class="mini-kpi-lbl">Net Δ / Θ (Daily)</div>
                <div class="mini-kpi-val" style="color:#00BBF9;">{net_delta:+.1f} / ₹{net_theta:+,.0f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_p = go.Figure()
    fig_p.add_trace(
        go.Scatter(
            x=s_grid,
            y=np.where(expiry_pnl >= 0, expiry_pnl, 0.0),
            name="Profit Zone",
            line=dict(width=0),
            fill="tozeroy",
            fillcolor="rgba(0, 245, 212, 0.22)",
            hoverinfo="skip",
        )
    )
    fig_p.add_trace(
        go.Scatter(
            x=s_grid,
            y=np.where(expiry_pnl < 0, expiry_pnl, 0.0),
            name="Loss Zone",
            line=dict(width=0),
            fill="tozeroy",
            fillcolor="rgba(255, 42, 109, 0.22)",
            hoverinfo="skip",
        )
    )
    fig_p.add_trace(
        go.Scatter(
            x=s_grid,
            y=expiry_pnl,
            name="Expiry P&L (₹)",
            line=dict(color="#00F5D4", width=3.5),
        )
    )
    fig_p.add_trace(
        go.Scatter(
            x=s_grid,
            y=t0_pnl,
            name="T+0 Live P&L (₹)",
            line=dict(color="#00BBF9", width=2.5, dash="dash"),
        )
    )
    fig_p.add_hline(y=0, line_color="#94A3B8", line_width=1.4)
    fig_p.add_vline(x=spot, line_dash="dot", line_color="#FFB703", annotation_text=f"Spot {spot:,.0f}")
    st.plotly_chart(
        style_plotly_fig(fig_p, f"{preset} · Live Payoff Profile", "Expiry Spot", "P&L (₹)", height=390),
        use_container_width=True,
    )

    leg_rows = []
    for lg in legs:
        side_col = "#00F5D4" if lg["side"] == "BUY" else "#FF2A6D"
        leg_rows.append(
            f"<tr>"
            f"<td style='text-align:left;color:{side_col};font-weight:800;'>{lg['side']} {lg['lots']}x</td>"
            f"<td>{lg['strike']:,.0f} {lg['right']}</td>"
            f"<td>₹{lg['prem']:,.2f}</td>"
            f"</tr>"
        )
    st.markdown(
        f"""
        <div class="quant-table-wrap">
            <table class="quant-table" style="font-size:0.95rem;">
                <thead><tr><th style="text-align:left;">Action</th><th>Contract</th><th>Live LTP</th></tr></thead>
                <tbody>{"".join(leg_rows)}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _body(symbol, expiry, window, show_all, show_all_greeks, lot, render_kpi_card, style_plotly_fig):
    res = _chain(symbol)
    all_df, spot = res["df"], res["spot"]
    df = all_df[all_df["expiry"] == expiry].sort_values("strike").reset_index(drop=True)
    if df.empty:
        st.warning("No rows for this expiry yet - pick another.")
        return

    live = res["source"] == "NSE LIVE"
    st.markdown(
        f'<span class="src-pill {"src-live" if live else "src-demo"}">'
        f'<span class="pulse-dot" style="background:currentColor"></span>'
        f'{res["source"]} · {symbol} · updated {res["ts"]:%H:%M:%S}</span>',
        unsafe_allow_html=True,
    )
    if not live:
        st.info(f"Live NSE feed unavailable; showing fallback chain so the terminal stays operational. ({res['error']})")

    T = days_to_expiry(expiry) / 365.0
    step, atm = A.strike_step(df), A.atm_strike(df, spot)

    if show_all:
        win = df.copy()
    else:
        win = df[(df["strike"] - atm).abs() <= window * step].copy()

    pcr = A.pcr_oi(df)
    mp = A.max_pain(df)
    aiv = A.atm_iv(df, spot)
    em = A.expected_move(df, spot)
    gdf, net_gex, flip = A.gamma_exposure(df, spot, T, lot)

    max_ce_row = df.loc[df["ce_oi"].idxmax()]
    max_pe_row = df.loc[df["pe_oi"].idxmax()]
    ce_wall_strike, ce_wall_oi = float(max_ce_row["strike"]), float(max_ce_row["ce_oi"])
    pe_wall_strike, pe_wall_oi = float(max_pe_row["strike"]), float(max_pe_row["pe_oi"])

    k = st.columns(6)
    cards = [
        ("Spot / ATM", f"{spot:,.1f}", f"ATM {atm:,.0f} · {days_to_expiry(expiry):.1f} DTE", "#00BBF9"),
        ("PCR (OI)", f"{pcr:.2f}", "BULLISH TILT" if pcr > 1.1 else "BEARISH TILT" if pcr < 0.9 else "BALANCED", "#00F5D4" if pcr >= 1 else "#FF2A6D"),
        ("Max Pain", f"{mp:,.0f}", f"{(mp - spot) / spot * 100:+.2f}% FROM SPOT", "#FFB703"),
        ("ATM IV", f"{aiv:.1f}%", f"EXP MOVE ±{em['straddle']:,.0f}", "#8B5CF6"),
        ("Call OI Wall (Res)", f"{ce_wall_strike:,.0f}", f"PEAK CE OI: {ce_wall_oi / 1e5:.1f}L", "#FF2A6D"),
        ("Put OI Wall (Sup)", f"{pe_wall_strike:,.0f}", f"PEAK PE OI: {pe_wall_oi / 1e5:.1f}L", "#00F5D4"),
    ]
    for col, c in zip(k, cards):
        with col:
            render_kpi_card(*c)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    left_panel, right_panel = st.columns([1.58, 1.0], gap="medium")

    with left_panel:
        hdr_l1, hdr_l2 = st.columns([2.2, 1.0])
        with hdr_l1:
            st.markdown(
                f"### 📊 Left Panel · Live Option Chain ({len(win)} Strikes · {'All' if show_all else f'±{window} ATM'})"
            )
        with hdr_l2:
            st.caption(f"Net GEX: **{net_gex / 1e7:+,.1f} Cr**")

        enriched_win = _enrich_chain_with_greeks_and_quotes(win, spot, T)
        st.markdown(_full_chain_html(enriched_win, atm, show_all_greeks=show_all_greeks), unsafe_allow_html=True)

    with right_panel:
        _render_strategy_panel(df, spot, atm, step, T, lot, style_plotly_fig)

    st.markdown('<div class="section-heading">OI Concentration Walls & Volatility Analytics</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        f = go.Figure()
        f.add_bar(x=win["strike"], y=win["ce_oi"], name="Call OI (Resistance)", marker_color="#FF2A6D")
        f.add_bar(x=win["strike"], y=win["pe_oi"], name="Put OI (Support)", marker_color="#00F5D4")
        f.add_vline(x=spot, line_dash="dot", line_color="#FFB703", annotation_text="Spot")
        f.add_vline(x=mp, line_dash="dash", line_color="#8B5CF6", annotation_text="Max Pain")
        f.update_layout(barmode="group")
        st.plotly_chart(style_plotly_fig(f, "Open Interest Concentration by Strike", "Strike", "OI (Contracts)"), use_container_width=True)

    with c2:
        f = go.Figure()
        f.add_bar(x=win["strike"], y=win["ce_chg_oi"], name="Call ΔOI", marker_color="#FF2A6D")
        f.add_bar(x=win["strike"], y=win["pe_chg_oi"], name="Put ΔOI", marker_color="#00F5D4")
        f.add_vline(x=spot, line_dash="dot", line_color="#FFB703")
        f.update_layout(barmode="group")
        st.plotly_chart(style_plotly_fig(f, "Intraday Change in OI (Fresh Positioning)", "Strike", "ΔOI"), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        pc = A.pain_curve(df)
        f = go.Figure(go.Scatter(x=pc.index, y=pc.values, fill="tozeroy", line=dict(color="#FFB703", width=3.5), name="Writer Payout"))
        f.add_vline(x=mp, line_dash="dash", line_color="#00F5D4", annotation_text=f"Max Pain {mp:,.0f}")
        f.add_vline(x=spot, line_dash="dot", line_color="#00BBF9", annotation_text="Spot")
        st.plotly_chart(style_plotly_fig(f, "Max Pain Curve (Option Writer Payout)", "Expiry Settlement", "Total Payout"), use_container_width=True)

    with c4:
        f = go.Figure()
        for col, name, colr in [("ce_iv", "Call IV", "#FF2A6D"), ("pe_iv", "Put IV", "#00F5D4")]:
            d = win[win[col] > 0]
            f.add_trace(go.Scatter(x=d["strike"], y=d[col], name=name, mode="lines+markers", line=dict(color=colr, width=3.2)))
        f.add_vline(x=spot, line_dash="dot", line_color="#FFB703")
        st.plotly_chart(style_plotly_fig(f, "Live Volatility Smile / Skew", "Strike", "IV (%)"), use_container_width=True)

    st.caption("Educational analytics from public data. Bid/Ask spreads are estimated around LTP when market depth is unavailable.")


def render_live_terminal(render_page_header, render_kpi_card, style_plotly_fig):
    st.markdown(UPGRADE_CSS, unsafe_allow_html=True)
    render_page_header(
        "00 / LIVE MARKET TERMINAL",
        "NSE & BSE Options Command Center",
        "Split-pane live option chain with full Greeks, bid/ask, OI walls, max pain, and real-time multi-leg strategy payoff modeling.",
    )
    tape = _tape()
    if tape:
        st.markdown(_tape_html(tape), unsafe_allow_html=True)

    t1, t2, t3, t4, t5, t6 = st.columns([1.15, 1.25, 1.15, 0.9, 0.9, 0.95])
    with t1:
        symbol = st.selectbox("Index / Underlying", TOP_SYMBOLS, index=0)
    expiries = _chain(symbol)["expiries"]
    with t2:
        expiry = st.selectbox("Expiry Date", expiries)
    with t3:
        window = st.slider("Strikes ± ATM", min_value=5, max_value=40, value=20, step=5)
    with t4:
        st.markdown("<div style='height:30px;'></div>", unsafe_allow_html=True)
        show_all = st.checkbox("All Strikes", value=False)
    with t5:
        default_l = int(EXTRA_LOT.get(symbol, DEFAULT_LOT.get(symbol, 500)))
        lot = st.number_input("Lot Size", min_value=1, max_value=5000, value=default_l)
    with t6:
        st.markdown("<div style='height:30px;'></div>", unsafe_allow_html=True)
        show_all_greeks = st.checkbox("Full Greeks", value=True)

    auto = st.toggle("Auto-refresh live chain (30s)", value=True)
    run_every = 30 if auto else None

    frag = getattr(st, "fragment", None)
    if frag:
        frag(run_every=run_every)(_body)(
            symbol, expiry, window, show_all, show_all_greeks, lot, render_kpi_card, style_plotly_fig
        )
    else:
        _body(symbol, expiry, window, show_all, show_all_greeks, lot, render_kpi_card, style_plotly_fig)