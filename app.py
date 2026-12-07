import streamlit as st
import numpy as np
import pandas as pd
import requests
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm, gaussian_kde

from modules.pricing import black_scholes, implied_volatility
from modules.greeks import calculate_greeks
from modules.strategies import calculate_strategy_payoff
from modules.risk import (
    historical_var_cvar,
    parametric_var_cvar,
    stress_test,
    DEFAULT_STRESS_SCENARIOS,
)
from modules.live_terminal import render_live_terminal
from modules.news_terminal import render_news_terminal
from modules.strategy_lab import render_strategy_lab

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="DERIVLENS | Quantitative Derivatives Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# FREE LIVE NSE DATA HELPERS
# --------------------------------------------------
NSE_SYMBOL_MAP = {
    "NIFTY 50": ("^NSEI", "NIFTY", True),
    "BANK NIFTY": ("^NSEBANK", "BANKNIFTY", True),
    "FINNIFTY": ("NIFTY_FIN_SERVICE.NS", "FINNIFTY", True),
    "RELIANCE": ("RELIANCE.NS", "RELIANCE", False),
    "HDFCBANK": ("HDFCBANK.NS", "HDFCBANK", False),
    "TCS": ("TCS.NS", "TCS", False),
    "INFY": ("INFY.NS", "INFY", False),
    "ICICIBANK": ("ICICIBANK.NS", "ICICIBANK", False),
    "SBIN": ("SBIN.NS", "SBIN", False),
}


@st.cache_data(ttl=120, show_spinner=False)
def fetch_nse_spot_and_returns(yf_ticker: str, period: str = "6mo"):
    hist = yf.Ticker(yf_ticker).history(period=period)
    if hist.empty or len(hist) < 2:
        raise ValueError(f"No data returned for {yf_ticker}")
    closes = hist["Close"].dropna()
    spot = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])
    chg_pct = ((spot - prev_close) / prev_close) * 100.0
    rets = closes.pct_change().dropna().to_numpy(dtype=float)
    realized_vol_pct = float(np.std(rets[-30:], ddof=1) * np.sqrt(252) * 100.0)
    return {
        "spot": spot,
        "chg_pct": chg_pct,
        "returns": rets,
        "realized_vol": realized_vol_pct,
    }


@st.cache_data(ttl=90, show_spinner=False)
def fetch_nse_option_chain_spot_iv(nse_symbol: str, is_index: bool = True):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain",
    }
    session = requests.Session()
    session.get("https://www.nseindia.com", headers=headers, timeout=6)
    endpoint = (
        f"https://www.nseindia.com/api/option-chain-indices?symbol={nse_symbol}"
        if is_index
        else f"https://www.nseindia.com/api/option-chain-equities?symbol={nse_symbol}"
    )
    resp = session.get(endpoint, headers=headers, timeout=8)
    resp.raise_for_status()
    payload = resp.json()
    records = payload.get("records", {})
    spot = float(records.get("underlyingValue", 0.0))
    data_rows = records.get("data", [])
    atm_row = min(
        [r for r in data_rows if r.get("CE") or r.get("PE")],
        key=lambda r: abs(float(r.get("strikePrice", 0)) - spot),
    )
    atm_strike = float(atm_row["strikePrice"])
    ce_iv = float(atm_row.get("CE", {}).get("impliedVolatility", 0.0))
    pe_iv = float(atm_row.get("PE", {}).get("impliedVolatility", 0.0))
    valid_ivs = [v for v in (ce_iv, pe_iv) if v > 0]
    atm_iv = float(np.mean(valid_ivs)) if valid_ivs else 16.0
    return {"spot": spot, "atm_strike": atm_strike, "atm_iv": atm_iv}


# --------------------------------------------------
# DESIGN SYSTEM: ULTRA-BOLD DISPLAY FONTS & NEON GLASS CSS
# --------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700;800&family=Orbitron:wght@700;800;900&family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Syne:wght@700;800&display=swap');

:root {
    --bg-canvas: #050811;
    --emerald: #00F5D4;
    --crimson: #FF2A6D;
    --cyan: #00BBF9;
    --violet: #8B5CF6;
    --amber: #FFB703;
    --text-primary: #F8FAFC;
    --text-muted: #94A3B8;
}

@keyframes fadeSlideUp {
    0% { opacity: 0; transform: translateY(14px); }
    100% { opacity: 1; transform: translateY(0); }
}

@keyframes pulseGlow {
    0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(0, 245, 212, 0.8); }
    50% { opacity: 0.7; box-shadow: 0 0 0 9px rgba(0, 245, 212, 0); }
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--text-primary);
}

.stApp {
    background-color: #050811 !important;
    background-image:
        radial-gradient(circle at 12% 10%, rgba(0, 245, 212, 0.10), transparent 36%),
        radial-gradient(circle at 88% 16%, rgba(139, 92, 246, 0.14), transparent 42%),
        radial-gradient(circle at 50% 92%, rgba(0, 187, 249, 0.08), transparent 45%) !important;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3.5rem !important;
    max-width: 1580px !important;
}

/* SIDEBAR OVERHAUL */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #060916 0%, #0D152C 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.25) !important;
    min-width: 315px !important;
}

.sidebar-brand-box {
    background: linear-gradient(135deg, rgba(0, 187, 249, 0.16), rgba(139, 92, 246, 0.20));
    border: 1.5px solid rgba(0, 245, 212, 0.45);
    border-radius: 16px;
    padding: 20px 18px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.55), inset 0 0 20px rgba(0, 245, 212, 0.08);
}

.brand-title {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 2.35rem !important;
    font-weight: 900 !important;
    letter-spacing: 2px !important;
    background: linear-gradient(90deg, #FFFFFF 0%, #00F5D4 50%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.15 !important;
    display: block;
}

.brand-subtitle {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    color: #94A3B8 !important;
    margin-top: 6px !important;
    letter-spacing: 1.2px !important;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    background: rgba(0, 245, 212, 0.12);
    border: 1px solid rgba(0, 245, 212, 0.4);
    border-radius: 999px;
    padding: 7px 14px;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.86rem !important;
    font-weight: 700 !important;
    color: #00F5D4 !important;
    margin-top: 12px;
}

.pulse-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background-color: #00F5D4;
    animation: pulseGlow 2s infinite;
    display: inline-block;
    flex-shrink: 0;
}

/* Sidebar Radio Buttons */
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: rgba(15, 23, 42, 0.72) !important;
    border: 1px solid rgba(56, 189, 248, 0.2) !important;
    border-radius: 12px !important;
    padding: 12px 15px !important;
    margin-bottom: 8px !important;
    transition: all 0.22s ease !important;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    border-color: #00F5D4 !important;
    background: rgba(0, 245, 212, 0.10) !important;
    transform: translateX(4px);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    color: #F1F5F9 !important;
}

/* MASSIVE STYLISH PAGE HEADLINES */
.hero-kicker {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.02rem !important;
    font-weight: 800 !important;
    letter-spacing: 2.5px !important;
    text-transform: uppercase;
    color: #00F5D4 !important;
    margin-bottom: 6px !important;
}

.hero-title {
    font-family: 'Syne', sans-serif !important;
    font-size: clamp(2.6rem, 4.2vw, 3.85rem) !important;
    font-weight: 800 !important;
    line-height: 1.06 !important;
    letter-spacing: -1.5px !important;
    background: linear-gradient(95deg, #FFFFFF 0%, #38BDF8 48%, #A78BFA 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    margin: 0 0 10px 0 !important;
    padding: 0 !important;
}

.hero-desc {
    font-size: 1.2rem !important;
    color: #CBD5E1 !important;
    margin-bottom: 16px !important;
}

.section-heading {
    font-family: 'Syne', sans-serif !important;
    font-size: 2.05rem !important;
    font-weight: 800 !important;
    color: #F8FAFC !important;
    margin-top: 1.4rem !important;
    margin-bottom: 0.85rem !important;
    padding-bottom: 8px;
    border-bottom: 2px solid rgba(0, 187, 249, 0.38);
}

/* INPUTS & WIDGETS */
.stNumberInput label p,
.stSelectbox label p,
.stTextInput label p,
.stTextArea label p,
.stSlider label p {
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    color: #E2E8F0 !important;
}

.stNumberInput input,
.stTextInput input,
.stTextArea textarea {
    background-color: rgba(11, 18, 34, 0.94) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
    border-radius: 10px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.14rem !important;
    min-height: 48px !important;
}

div[data-baseweb="select"] > div {
    background-color: rgba(11, 18, 34, 0.94) !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
    border-radius: 10px !important;
    min-height: 48px !important;
    font-size: 1.12rem !important;
}

/* BUTTONS */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(135deg, #00BBF9 0%, #8B5CF6 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 12px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.14rem !important;
    font-weight: 800 !important;
    min-height: 52px !important;
    box-shadow: 0 8px 24px rgba(0, 187, 249, 0.3) !important;
    transition: all 0.22s ease !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 12px 32px rgba(0, 245, 212, 0.42) !important;
}

/* LIVE TICKER RIBBON */
.ticker-ribbon {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    background: rgba(11, 18, 34, 0.88);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 18px;
    backdrop-filter: blur(14px);
}

.ticker-item {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 10px;
    padding: 7px 14px;
}

.ticker-lbl {
    font-size: 0.92rem;
    font-weight: 700;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

.ticker-val {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
    font-size: 1.15rem;
    font-weight: 800;
}

/* GLASSMORPHIC KPI CARDS */
.kpi-card {
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(56, 189, 248, 0.26);
    border-radius: 16px;
    padding: 18px 18px;
    box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.78);
    transition: transform 0.22s ease, border-color 0.22s ease;
    height: 100%;
}

.kpi-card:hover {
    transform: translateY(-4px);
    border-color: #00F5D4;
}

.kpi-label {
    font-size: 0.96rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #94A3B8;
    margin-bottom: 8px;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
    font-size: clamp(1.75rem, 2.05vw, 2.35rem);
    font-weight: 800;
    line-height: 1.15;
    white-space: nowrap;
    margin-bottom: 10px;
}

.kpi-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.88rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 8px;
}

/* GREEK GAUGE CARDS */
.greek-card {
    background: rgba(15, 23, 42, 0.80);
    border: 1px solid rgba(139, 92, 246, 0.28);
    border-radius: 16px;
    padding: 18px 18px;
    box-shadow: 0 10px 28px -10px rgba(0, 0, 0, 0.75);
    transition: transform 0.22s ease, border-color 0.22s ease;
}

.greek-card:hover {
    transform: translateY(-4px);
    border-color: #38BDF8;
}

.greek-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}

.greek-name {
    font-size: 1.02rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #CBD5E1;
}

.greek-symbol {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.3rem;
    font-weight: 800;
}

.greek-val {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
    font-size: clamp(1.7rem, 1.95vw, 2.15rem);
    font-weight: 800;
    white-space: nowrap;
    margin: 4px 0 10px 0;
}

.gauge-track {
    width: 100%;
    height: 8px;
    background: rgba(148, 163, 184, 0.18);
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 8px;
}

.gauge-fill {
    height: 100%;
    border-radius: 999px;
}

.greek-sub {
    font-size: 0.94rem;
    color: #94A3B8;
}

/* QUANT TABLES */
.quant-table-wrap {
    overflow-x: auto;
    border-radius: 16px;
    border: 1px solid rgba(56, 189, 248, 0.28);
    background: rgba(11, 18, 34, 0.88);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.65);
    margin-top: 8px;
}

table.quant-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
    font-size: 1.05rem;
}

table.quant-table thead th {
    position: sticky;
    top: 0;
    background: #0F172A;
    color: #38BDF8;
    font-weight: 800;
    text-transform: uppercase;
    font-size: 0.94rem;
    letter-spacing: 0.8px;
    padding: 14px;
    border-bottom: 2px solid rgba(56, 189, 248, 0.35);
    text-align: right;
}

table.quant-table thead th:first-child { text-align: left; }
table.quant-table tbody tr { border-bottom: 1px solid rgba(148, 163, 184, 0.12); }
table.quant-table tbody tr:nth-child(even) { background: rgba(15, 23, 42, 0.45); }
table.quant-table tbody tr:hover { background: rgba(0, 187, 249, 0.14); }
table.quant-table tbody tr.atm-row {
    background: rgba(0, 245, 212, 0.14) !important;
    border-top: 1px solid rgba(0, 245, 212, 0.5);
    border-bottom: 1px solid rgba(0, 245, 212, 0.5);
}

table.quant-table td {
    padding: 12px 14px;
    text-align: right;
    color: #E2E8F0;
    font-weight: 600;
}

table.quant-table td:first-child { text-align: left; font-weight: 700; }

.pill-pos { background: rgba(0, 245, 212, 0.16); color: #00F5D4; padding: 3px 9px; border-radius: 6px; font-weight: 700; }
.pill-neg { background: rgba(255, 42, 109, 0.18); color: #FF2A6D; padding: 3px 9px; border-radius: 6px; font-weight: 700; }
.pill-warn { background: rgba(255, 183, 3, 0.18); color: #FFB703; padding: 3px 9px; border-radius: 6px; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# UI & CHART HELPER COMPONENTS
# --------------------------------------------------
def render_page_header(kicker: str, title: str, description: str):
    st.markdown(
        f"""
        <div>
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ticker_bar(items: list[tuple[str, str, str]]):
    badges = [
        f'<div class="ticker-item">'
        f'<span class="pulse-dot" style="background:{color};"></span>'
        f'<span class="ticker-lbl">{label}</span>'
        f'<span class="ticker-val" style="color:{color};">{val}</span>'
        f"</div>"
        for label, val, color in items
    ]
    st.markdown(f'<div class="ticker-ribbon">{"".join(badges)}</div>', unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    badge_text: str,
    accent_color: str = "#00F5D4",
    badge_bg: str = "rgba(0, 245, 212, 0.14)",
):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{accent_color}; text-shadow: 0 0 22px {accent_color}44;">
                {value}
            </div>
            <span class="kpi-badge" style="color:{accent_color}; background:{badge_bg}; border: 1px solid {accent_color}55;">
                {badge_text}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_greek_card(name: str, symbol: str, value: float, pct_fill: float, color: str, subtitle: str):
    clamped = max(4.0, min(100.0, float(pct_fill)))
    st.markdown(
        f"""
        <div class="greek-card">
            <div class="greek-header">
                <span class="greek-name">{name}</span>
                <span class="greek-symbol" style="color:{color};">{symbol}</span>
            </div>
            <div class="greek-val" style="color:{color};">{value:+.5f}</div>
            <div class="gauge-track">
                <div class="gauge-fill" style="width:{clamped:.1f}%; background: linear-gradient(90deg, {color}88, {color});"></div>
            </div>
            <div class="greek-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 430) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Syne", size=20, color="#F8FAFC"), x=0.02, y=0.95),
        template="plotly_dark",
        paper_bgcolor="#0B1222",
        plot_bgcolor="#0B1222",
        height=height,
        font=dict(family="Plus Jakarta Sans", color="#E2E8F0", size=15),
        margin=dict(l=35, r=28, t=72, b=45),
        xaxis_title=x_title,
        yaxis_title=y_title,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#00BBF9", font=dict(family="JetBrains Mono", size=14)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=14)),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.35)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.35)")
    return fig


def get_bsm_t0_strategy_value(strategy, spots, strike_1, strike_2, T, r, sigma, net_entry_cost, lots=1):
    vals = []
    for s in spots:
        s_val = float(max(s, 0.01))
        if strategy == "Long Call":
            pos = black_scholes(s_val, strike_1, T, r, sigma, "call")
        elif strategy == "Long Put":
            pos = black_scholes(s_val, strike_1, T, r, sigma, "put")
        elif strategy == "Bull Call Spread":
            pos = black_scholes(s_val, strike_1, T, r, sigma, "call") - black_scholes(s_val, strike_2, T, r, sigma, "call")
        elif strategy == "Bear Put Spread":
            pos = black_scholes(s_val, strike_2, T, r, sigma, "put") - black_scholes(s_val, strike_1, T, r, sigma, "put")
        elif strategy == "Long Straddle":
            pos = black_scholes(s_val, strike_1, T, r, sigma, "call") + black_scholes(s_val, strike_1, T, r, sigma, "put")
        elif strategy == "Short Strangle":
            pos = -black_scholes(s_val, strike_1, T, r, sigma, "put") - black_scholes(s_val, strike_2, T, r, sigma, "call")
        else:
            pos = 0.0
        vals.append((pos - net_entry_cost) * lots)
    return np.array(vals, dtype=float)


def get_strategy_net_greeks(strategy, spots, strike_1, strike_2, T, r, sigma, lots=1):
    out = {k: [] for k in ["Delta", "Gamma", "Theta", "Vega", "Rho"]}
    T_safe = max(T, 1e-4)
    for s in spots:
        s_val = float(max(s, 0.01))
        if strategy == "Long Call":
            g = calculate_greeks(s_val, strike_1, T_safe, r, sigma, "call")
            comb = {k: g[k] for k in out}
        elif strategy == "Long Put":
            g = calculate_greeks(s_val, strike_1, T_safe, r, sigma, "put")
            comb = {k: g[k] for k in out}
        elif strategy == "Bull Call Spread":
            g1 = calculate_greeks(s_val, strike_1, T_safe, r, sigma, "call")
            g2 = calculate_greeks(s_val, strike_2, T_safe, r, sigma, "call")
            comb = {k: g1[k] - g2[k] for k in out}
        elif strategy == "Bear Put Spread":
            g1 = calculate_greeks(s_val, strike_1, T_safe, r, sigma, "put")
            g2 = calculate_greeks(s_val, strike_2, T_safe, r, sigma, "put")
            comb = {k: g2[k] - g1[k] for k in out}
        elif strategy == "Long Straddle":
            gc = calculate_greeks(s_val, strike_1, T_safe, r, sigma, "call")
            gp = calculate_greeks(s_val, strike_1, T_safe, r, sigma, "put")
            comb = {k: gc[k] + gp[k] for k in out}
        elif strategy == "Short Strangle":
            gp = calculate_greeks(s_val, strike_1, T_safe, r, sigma, "put")
            gc = calculate_greeks(s_val, strike_2, T_safe, r, sigma, "call")
            comb = {k: -gp[k] - gc[k] for k in out}
        else:
            comb = {k: 0.0 for k in out}
        for k in out:
            out[k].append(comb[k] * lots)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "p1_params" not in st.session_state:
    st.session_state.p1_params = {
        "S": 24500.0,
        "K": 24500.0,
        "days": 21,
        "r": 6.50,
        "sigma": 16.5,
        "option_type": "call",
        "q": 1.15,
    }
if "iv_solved" not in st.session_state:
    st.session_state.iv_solved = None
if "nse_status" not in st.session_state:
    st.session_state.nse_status = "Manual / Default"

if "strat_preset" not in st.session_state:
    st.session_state.strat_preset = "Bull Call Spread"
    st.session_state.s_spot = 100.0
    st.session_state.s_k1 = 98.0
    st.session_state.s_p1 = 5.40
    st.session_state.s_k2 = 106.0
    st.session_state.s_p2 = 2.10


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand-box">
            <span class="brand-title">DERIVLENS</span>
            <div class="brand-subtitle">QUANT DERIVATIVES TERMINAL</div>
            <div class="status-pill">
                <span class="pulse-dot"></span>
                NSE LIVE + BSM ENGINE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "TERMINAL WORKSPACE",
        [
            "00 · Live Market Terminal",
            "01 · Valuation & Greeks",
            "02 · Strategy Architect",
            "03 · Risk & VaR Command",
            "04 · Scenario Stress Lab",
            "05 · Breaking News Wire",
            "06 · 22-Strategy Backtest Lab",
        ],
    )

    st.divider()
    st.markdown(
        """
        <div style="background: rgba(15,23,42,0.78); border:1px solid rgba(56,189,248,0.24); border-radius:14px; padding:16px;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.92rem; color:#00F5D4; font-weight:800; margin-bottom:8px;">
                FREE NSE DATA FEED
            </div>
            <div style="font-size:0.98rem; color:#CBD5E1; line-height:1.55;">
                • <b>yfinance</b>: ^NSEI, ^NSEBANK, .NS stocks<br>
                • <b>NSE API</b>: Live Option Chain ATM IV<br>
                • <b>Engine</b>: Black-Scholes & Brent IV
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================================================
# PAGE 0: 00 / LIVE MARKET TERMINAL
# ==================================================
if page == "00 · Live Market Terminal":
    render_live_terminal(render_page_header, render_kpi_card, style_plotly_fig)


# ==================================================
# PAGE 1: 01 / VALUATION ENGINE
# ==================================================
elif page == "01 · Valuation & Greeks":
    render_page_header(
        "01 / VALUATION ENGINE",
        "Options Pricing & Greeks Lab",
        "Sync live NSE spot & implied volatility or model custom Black-Scholes-Merton surfaces and 15-strike chains.",
    )

    nse_c1, nse_c2, nse_c3 = st.columns([1.4, 1.1, 1.3])
    with nse_c1:
        selected_nse = st.selectbox("NSE Underlying Symbol", list(NSE_SYMBOL_MAP.keys()), index=0)
    with nse_c2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        sync_nse_btn = st.button("📡 SYNC LIVE NSE SPOT & IV", use_container_width=True)
    with nse_c3:
        st.markdown("<div style='height:34px;'></div>", unsafe_allow_html=True)
        st.caption(f"Feed Status: **{st.session_state.nse_status}**")

    if sync_nse_btn:
        yf_sym, nse_sym, is_idx = NSE_SYMBOL_MAP[selected_nse]
        with st.spinner(f"Fetching live NSE data for {selected_nse}..."):
            try:
                oc_data = fetch_nse_option_chain_spot_iv(nse_sym, is_idx)
                st.session_state.p1_params["S"] = round(oc_data["spot"], 2)
                st.session_state.p1_params["K"] = round(oc_data["atm_strike"], 2)
                st.session_state.p1_params["sigma"] = round(oc_data["atm_iv"], 2)
                st.session_state.nse_status = f"Live NSE Option Chain ({selected_nse})"
                st.rerun()
            except Exception:
                try:
                    yf_data = fetch_nse_spot_and_returns(yf_sym)
                    step = 50.0 if yf_data["spot"] > 5000 else 10.0
                    atm_k = round(yf_data["spot"] / step) * step
                    st.session_state.p1_params["S"] = round(yf_data["spot"], 2)
                    st.session_state.p1_params["K"] = float(atm_k)
                    st.session_state.p1_params["sigma"] = round(yf_data["realized_vol"], 2)
                    st.session_state.nse_status = f"Live Yahoo/NSE Feed ({selected_nse} {yf_data['chg_pct']:+.2f}%)"
                    st.rerun()
                except Exception as yf_err:
                    st.error(f"Could not fetch live NSE feed: {yf_err}")

    with st.form("pricing_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            S_in = st.number_input("Spot Price (S)", min_value=0.01, value=float(st.session_state.p1_params["S"]), step=10.0)
            K_in = st.number_input("Strike Price (K)", min_value=0.01, value=float(st.session_state.p1_params["K"]), step=10.0)
        with c2:
            days_in = st.number_input("Days to Expiry (DTE)", min_value=1, max_value=1825, value=int(st.session_state.p1_params["days"]), step=1)
            r_in = st.number_input("Risk-Free Rate (%)", min_value=0.0, max_value=50.0, value=float(st.session_state.p1_params["r"]), step=0.25)
        with c3:
            sigma_in = st.number_input("Implied Volatility (%)", min_value=0.5, max_value=300.0, value=float(st.session_state.p1_params["sigma"]), step=0.5)
            q_in = st.number_input("Dividend Yield (%)", min_value=0.0, max_value=50.0, value=float(st.session_state.p1_params["q"]), step=0.1)
        with c4:
            opt_in = st.selectbox(
                "Contract Right",
                ["call", "put"],
                index=0 if st.session_state.p1_params["option_type"] == "call" else 1,
                format_func=lambda x: "CALL (CE)" if x == "call" else "PUT (PE)",
            )
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("⚡ COMPUTE VALUATION & SURFACE", use_container_width=True)

    if submitted:
        st.session_state.p1_params = {
            "S": S_in,
            "K": K_in,
            "days": days_in,
            "r": r_in,
            "sigma": sigma_in,
            "option_type": opt_in,
            "q": q_in,
        }

    p = st.session_state.p1_params
    S, K, days, r_pct, sigma_pct, opt_type, q_pct = (
        p["S"], p["K"], p["days"], p["r"], p["sigma"], p["option_type"], p["q"]
    )
    T = days / 365.0
    r = r_pct / 100.0
    sigma = sigma_pct / 100.0
    q = q_pct / 100.0

    try:
        price = black_scholes(S, K, T, r, sigma, opt_type, q)
        greeks = calculate_greeks(S, K, T, r, sigma, opt_type, q)

        intrinsic = max(S - K, 0.0) if opt_type == "call" else max(K - S, 0.0)
        extrinsic = max(price - intrinsic, 0.0)
        breakeven = K + price if opt_type == "call" else K - price
        omega = abs(greeks["Delta"]) * (S / price) if price > 1e-6 else 0.0

        moneyness_pct = ((S - K) / K) * 100.0 if opt_type == "call" else ((K - S) / K) * 100.0
        if abs(S - K) / K < 0.0025:
            m_tag, m_color = "ATM · AT-THE-MONEY", "#FFB703"
        elif (opt_type == "call" and S > K) or (opt_type == "put" and S < K):
            m_tag, m_color = f"ITM · +{abs(moneyness_pct):.2f}%", "#00F5D4"
        else:
            m_tag, m_color = f"OTM · -{abs(moneyness_pct):.2f}%", "#FF2A6D"

        render_ticker_bar(
            [
                ("SPOT", f"{S:,.2f}", "#00BBF9"),
                ("STRIKE", f"{K:,.2f}", "#E2E8F0"),
                ("IV", f"{sigma_pct:.2f}%", "#8B5CF6"),
                ("DTE", f"{days}d", "#FFB703"),
                ("RF RATE", f"{r_pct:.2f}%", "#00F5D4"),
                ("CONTRACT", opt_type.upper(), "#00F5D4" if opt_type == "call" else "#FF2A6D"),
            ]
        )

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        with k1:
            render_kpi_card("Theoretical Price", f"{price:,.2f}", "BSM FAIR VALUE", "#00BBF9", "rgba(0, 187, 249, 0.15)")
        with k2:
            render_kpi_card("Intrinsic Value", f"{intrinsic:,.2f}", f"{(intrinsic / price * 100 if price > 0 else 0):.1f}% OF PREMIUM", "#00F5D4")
        with k3:
            render_kpi_card("Time (Extrinsic)", f"{extrinsic:,.2f}", f"{(extrinsic / price * 100 if price > 0 else 0):.1f}% TIME VALUE", "#8B5CF6", "rgba(139, 92, 246, 0.16)")
        with k4:
            render_kpi_card("Moneyness", m_tag.split(" · ")[0], m_tag, m_color, f"{m_color}22")
        with k5:
            render_kpi_card("Expiry Breakeven", f"{breakeven:,.2f}", f"{((breakeven - S) / S * 100):+.2f}% MOVE REQ", "#FFB703", "rgba(255, 183, 3, 0.15)")
        with k6:
            render_kpi_card("Effective Leverage", f"{omega:.2f}x", "OMEGA ELASTICITY", "#38BDF8", "rgba(56, 189, 248, 0.15)")

        st.markdown('<div class="section-heading">First & Second Order Greeks Matrix</div>', unsafe_allow_html=True)
        g_cols = st.columns(5)
        with g_cols[0]:
            render_greek_card("Delta", "Δ", greeks["Delta"], abs(greeks["Delta"]) * 100.0, "#00F5D4", "Price change per +1.00 spot move")
        with g_cols[1]:
            render_greek_card("Gamma", "Γ", greeks["Gamma"], min(100.0, greeks["Gamma"] * S * 12.0), "#8B5CF6", "Delta acceleration per +1.00 spot")
        with g_cols[2]:
            render_greek_card("Theta (Daily)", "Θ", greeks["Theta"], min(100.0, (abs(greeks["Theta"]) / max(price, 1e-4)) * 450.0), "#FF2A6D", "Daily calendar time-value decay")
        with g_cols[3]:
            render_greek_card("Vega (1% IV)", "ν", greeks["Vega"], min(100.0, (abs(greeks["Vega"]) / max(price, 1e-4)) * 260.0), "#00BBF9", "Value gain per +1.0% volatility spike")
        with g_cols[4]:
            render_greek_card("Rho (1% Rate)", "ρ", greeks["Rho"], min(100.0, (abs(greeks["Rho"]) / max(price, 1e-4)) * 300.0), "#FFB703", "Sensitivity to +100 bps rate shift")

        st.markdown('<div class="section-heading">Quantitative Sensitivity & Volatility Surfaces</div>', unsafe_allow_html=True)
        spot_grid = np.linspace(S * 0.72, S * 1.28, 120)
        bsm_curve = np.array([black_scholes(s_i, K, T, r, sigma, opt_type, q) for s_i in spot_grid])
        intr_curve = np.array([max(s_i - K, 0.0) if opt_type == "call" else max(K - s_i, 0.0) for s_i in spot_grid])

        row1_c1, row1_c2 = st.columns(2)
        with row1_c1:
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(x=spot_grid, y=bsm_curve, name="BSM Theoretical Value", line=dict(color="#00BBF9", width=3.5), fill="tozeroy", fillcolor="rgba(0, 187, 249, 0.12)"))
            fig1.add_trace(go.Scatter(x=spot_grid, y=intr_curve, name="Intrinsic Payoff Floor", line=dict(color="#FFB703", width=2.8, dash="dash")))
            fig1.add_vline(x=S, line_dash="dot", line_color="#00F5D4", annotation_text=f"Spot {S:,.1f}")
            fig1.add_vline(x=K, line_dash="dash", line_color="#FF2A6D", annotation_text=f"Strike {K:,.1f}")
            st.plotly_chart(style_plotly_fig(fig1, "Option Price vs. Intrinsic Value Curve", "Underlying Spot Price", "Option Value"), use_container_width=True)

        with row1_c2:
            deltas_arr = [calculate_greeks(s_i, K, T, r, sigma, opt_type, q)["Delta"] for s_i in spot_grid]
            gammas_arr = [calculate_greeks(s_i, K, T, r, sigma, opt_type, q)["Gamma"] for s_i in spot_grid]
            fig2 = make_subplots(specs=[[{"secondary_y": True}]])
            fig2.add_trace(go.Scatter(x=spot_grid, y=deltas_arr, name="Delta (Δ)", line=dict(color="#00F5D4", width=3.5)), secondary_y=False)
            fig2.add_trace(go.Scatter(x=spot_grid, y=gammas_arr, name="Gamma (Γ)", line=dict(color="#8B5CF6", width=3.5), fill="tozeroy", fillcolor="rgba(139, 92, 246, 0.14)"), secondary_y=True)
            fig2.add_vline(x=S, line_dash="dot", line_color="#38BDF8")
            fig2 = style_plotly_fig(fig2, "Delta & Gamma Curvature Across Spot", "Underlying Spot Price", "Delta (Δ)")
            fig2.update_yaxes(title_text="Gamma (Γ)", secondary_y=True, gridcolor="rgba(148,163,184,0.08)")
            st.plotly_chart(fig2, use_container_width=True)

        row2_c1, row2_c2 = st.columns(2)
        with row2_c1:
            dte_grid = np.linspace(max(days, 5), 0.01, 80)
            t_grid = dte_grid / 365.0
            v_low = [black_scholes(S, K, t_i, r, max(sigma * 0.65, 0.02), opt_type, q) for t_i in t_grid]
            v_mid = [black_scholes(S, K, t_i, r, sigma, opt_type, q) for t_i in t_grid]
            v_high = [black_scholes(S, K, t_i, r, sigma * 1.45, opt_type, q) for t_i in t_grid]

            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=dte_grid, y=v_high, name=f"High Vol ({sigma_pct * 1.45:.1f}%)", line=dict(color="#FF2A6D", width=2.8, dash="dot")))
            fig3.add_trace(go.Scatter(x=dte_grid, y=v_mid, name=f"Current IV ({sigma_pct:.1f}%)", line=dict(color="#00F5D4", width=3.6), fill="tozeroy", fillcolor="rgba(0, 245, 212, 0.12)"))
            fig3.add_trace(go.Scatter(x=dte_grid, y=v_low, name=f"Low Vol ({sigma_pct * 0.65:.1f}%)", line=dict(color="#00BBF9", width=2.8, dash="dash")))
            fig3 = style_plotly_fig(fig3, "Theta Time-Decay Acceleration Across Volatility Regimes", "Days Remaining to Expiry", "Option Value")
            fig3.update_xaxes(autorange="reversed")
            st.plotly_chart(fig3, use_container_width=True)

        with row2_c2:
            s_surf = np.linspace(S * 0.80, S * 1.20, 24)
            iv_surf = np.linspace(0.08, 0.75, 24)
            Z_surf = np.array([[black_scholes(s_val, K, T, r, iv_val, opt_type, q) for s_val in s_surf] for iv_val in iv_surf])
            fig4 = go.Figure(
                data=[
                    go.Surface(
                        x=s_surf,
                        y=iv_surf * 100.0,
                        z=Z_surf,
                        colorscale=[[0.0, "#0F172A"], [0.25, "#3B82F6"], [0.55, "#8B5CF6"], [0.8, "#00BBF9"], [1.0, "#00F5D4"]],
                    )
                ]
            )
            fig4 = style_plotly_fig(fig4, "3D Pricing Surface (Spot × Implied Volatility)", "", "")
            fig4.update_layout(
                scene=dict(
                    xaxis=dict(title="Spot Price", backgroundcolor="#0B1222"),
                    yaxis=dict(title="IV (%)", backgroundcolor="#0B1222"),
                    zaxis=dict(title="Option Value", backgroundcolor="#0B1222"),
                ),
                margin=dict(l=10, r=10, t=65, b=15),
            )
            st.plotly_chart(fig4, use_container_width=True)

        st.markdown('<div class="section-heading">15-Strike Institutional Option Chain Matrix</div>', unsafe_allow_html=True)
        step_size = max(round(S * 0.015, 2), 0.5) if S < 500 else round(S * 0.01, -1)
        if step_size <= 0:
            step_size = 1.0
        atm_base = round(S / step_size) * step_size
        strikes_chain = [round(atm_base + i * step_size, 2) for i in range(-7, 8)]

        rows_html = []
        for k_row in strikes_chain:
            if k_row <= 0:
                continue
            c_px = black_scholes(S, k_row, T, r, sigma, "call", q)
            p_px = black_scholes(S, k_row, T, r, sigma, "put", q)
            c_gr = calculate_greeks(S, k_row, T, r, sigma, "call", q)
            p_gr = calculate_greeks(S, k_row, T, r, sigma, "put", q)
            m_diff = ((k_row - S) / S) * 100.0
            is_atm = abs(k_row - atm_base) < (step_size * 0.25)
            row_cls = 'class="atm-row"' if is_atm else ""
            atm_tag = ' <span class="pill-pos">ATM</span>' if is_atm else ""
            rows_html.append(
                f"<tr {row_cls}>"
                f"<td>{k_row:,.2f}{atm_tag}</td>"
                f"<td>{m_diff:+.2f}%</td>"
                f"<td style='color:#00F5D4;'>{c_px:,.2f}</td>"
                f"<td style='color:#38BDF8;'>{c_gr['Delta']:+.3f}</td>"
                f"<td>{c_gr['Gamma']:.5f}</td>"
                f"<td style='color:#FF2A6D;'>{c_gr['Theta']:.3f}</td>"
                f"<td>{c_gr['Vega']:.3f}</td>"
                f"<td style='color:#FFB703;'>{p_gr['Delta']:+.3f}</td>"
                f"<td style='color:#FF2A6D;'>{p_px:,.2f}</td>"
                f"</tr>"
            )

        st.markdown(
            f"""
            <div class="quant-table-wrap">
                <table class="quant-table">
                    <thead>
                        <tr>
                            <th>Strike (K)</th>
                            <th>Dist vs Spot</th>
                            <th>Call Price</th>
                            <th>Call Δ</th>
                            <th>Gamma Γ</th>
                            <th>Theta Θ</th>
                            <th>Vega ν</th>
                            <th>Put Δ</th>
                            <th>Put Price</th>
                        </tr>
                    </thead>
                    <tbody>{"".join(rows_html)}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-heading">Brent Implied Volatility Solver</div>', unsafe_allow_html=True)
        iv_c1, iv_c2 = st.columns([1.1, 1.4])
        with iv_c1:
            with st.form("iv_solver_form"):
                mkt_premium = st.number_input("Observed Market Option Premium", min_value=0.01, value=float(round(price * 1.08, 2)), step=0.5)
                solve_btn = st.form_submit_button("🔍 SOLVE IMPLIED VOLATILITY", use_container_width=True)

            if solve_btn:
                try:
                    solved = implied_volatility(mkt_premium, S, K, T, r, opt_type, q)
                    st.session_state.iv_solved = (mkt_premium, solved * 100.0)
                except Exception as exc:
                    st.error(f"IV Solver Bound Error: {exc}")

            if st.session_state.iv_solved is not None:
                obs_p, solved_pct = st.session_state.iv_solved
                spread_iv = solved_pct - sigma_pct
                render_kpi_card(f"Solved IV (@ {obs_p:,.2f})", f"{solved_pct:.2f}%", f"{spread_iv:+.2f}% VS INPUT IV", "#00F5D4" if spread_iv >= 0 else "#FFB703")
            else:
                render_kpi_card("Solver Standby", f"{sigma_pct:.2f}%", "ENTER PREMIUM TO SOLVE", "#8B5CF6")

        with iv_c2:
            smile_strikes = np.linspace(S * 0.85, S * 1.15, 25)
            money_rel = (smile_strikes - S) / S
            smile_curve = sigma_pct + 95.0 * (money_rel**2) - 12.0 * money_rel
            fig_iv = go.Figure()
            fig_iv.add_trace(go.Scatter(x=smile_strikes, y=smile_curve, name="Model Volatility Skew", line=dict(color="#8B5CF6", width=3.5), fill="tozeroy", fillcolor="rgba(139, 92, 246, 0.14)"))
            fig_iv.add_hline(y=sigma_pct, line_dash="dash", line_color="#00BBF9", annotation_text="Input IV")
            if st.session_state.iv_solved is not None:
                fig_iv.add_trace(
                    go.Scatter(
                        x=[K],
                        y=[st.session_state.iv_solved[1]],
                        mode="markers+text",
                        name="Solved Market IV",
                        text=[f"Solved {st.session_state.iv_solved[1]:.2f}%"],
                        textposition="top center",
                        marker=dict(color="#00F5D4", size=14, line=dict(color="#FFFFFF", width=2)),
                    )
                )
            st.plotly_chart(style_plotly_fig(fig_iv, "Implied Volatility Skew & Solved Premium Benchmark", "Strike Price", "IV (%)", height=320), use_container_width=True)

    except Exception as e:
        st.error(f"Valuation calculation error: {e}")


# ==================================================
# PAGE 2: 02 / STRATEGY ARCHITECT
# ==================================================
elif page == "02 · Strategy Architect":
    render_page_header(
        "02 / STRATEGY ARCHITECT",
        "Multi-Leg Options Strategy Analyzer",
        "Payoff topography, T+0 vs. expiration theta convergence, net portfolio Greeks, and scenario payoff matrices.",
    )

    PRESETS = {
        "Long Call": (100.0, 100.0, 4.80, 110.0, 0.0),
        "Long Put": (100.0, 100.0, 4.50, 110.0, 0.0),
        "Bull Call Spread": (100.0, 98.0, 5.40, 106.0, 2.10),
        "Bear Put Spread": (100.0, 94.0, 1.90, 102.0, 5.20),
        "Long Straddle": (100.0, 100.0, 4.60, 100.0, 4.40),
        "Short Strangle": (100.0, 92.0, 2.25, 108.0, 2.15),
    }

    p_cols = st.columns(6)
    for idx, (p_name, vals) in enumerate(PRESETS.items()):
        if p_cols[idx].button(p_name, use_container_width=True):
            st.session_state.strat_preset = p_name
            st.session_state.s_spot, st.session_state.s_k1, st.session_state.s_p1, st.session_state.s_k2, st.session_state.s_p2 = vals

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        strategy = st.selectbox("Active Strategy", list(PRESETS.keys()), index=list(PRESETS.keys()).index(st.session_state.strat_preset))
        st.session_state.strat_preset = strategy
        spot_now = st.number_input("Current Spot Price", min_value=1.0, value=float(st.session_state.s_spot), step=1.0)
    with c2:
        strike_1 = st.number_input("Strike 1 (K1)", min_value=0.01, value=float(st.session_state.s_k1), step=1.0)
        premium_1 = st.number_input("Premium 1", min_value=0.0, value=float(st.session_state.s_p1), step=0.25)
    with c3:
        strike_2 = st.number_input("Strike 2 (K2)", min_value=0.01, value=float(st.session_state.s_k2), step=1.0)
        premium_2 = st.number_input("Premium 2", min_value=0.0, value=float(st.session_state.s_p2), step=0.25)
    with c4:
        s_days = st.number_input("Days to Expiry", min_value=1, max_value=365, value=30)
        lots = st.number_input("Lot Multiplier", min_value=1, max_value=10000, value=1, step=1)

    s_iv_pct = st.slider("Strategy Implied Volatility (%)", min_value=5.0, max_value=120.0, value=22.0, step=1.0)

    if strategy in ["Bull Call Spread", "Bear Put Spread", "Short Strangle"] and strike_2 <= strike_1:
        st.error(f"For {strategy}, Strike 2 (K2) must be greater than Strike 1 (K1).")
    else:
        k2_arg = strike_1 if strategy == "Long Straddle" else strike_2
        spots = np.linspace(min(spot_now, strike_1, k2_arg) * 0.72, max(spot_now, strike_1, k2_arg) * 1.28, 300)

        try:
            expiry_pnl = calculate_strategy_payoff(strategy, spots, strike_1, premium_1, k2_arg, premium_2) * lots
            if strategy in ["Long Call", "Long Put"]:
                net_cost = premium_1
            elif strategy == "Bull Call Spread":
                net_cost = premium_1 - premium_2
            elif strategy == "Bear Put Spread":
                net_cost = premium_2 - premium_1
            elif strategy == "Long Straddle":
                net_cost = premium_1 + premium_2
            else:
                net_cost = -(premium_1 + premium_2)

            T_strat, r_strat, iv_strat = s_days / 365.0, 0.065, s_iv_pct / 100.0
            t0_pnl = get_bsm_t0_strategy_value(strategy, spots, strike_1, k2_arg, T_strat, r_strat, iv_strat, net_cost, lots)
            t50_pnl = get_bsm_t0_strategy_value(strategy, spots, strike_1, k2_arg, T_strat * 0.5, r_strat, iv_strat, net_cost, lots)
            t25_pnl = get_bsm_t0_strategy_value(strategy, spots, strike_1, k2_arg, T_strat * 0.25, r_strat, iv_strat, net_cost, lots)

            max_prof, min_loss = float(np.max(expiry_pnl)), float(np.min(expiry_pnl))
            unbounded_up = strategy in ["Long Call", "Long Straddle"]
            unbounded_dn = strategy == "Short Strangle"
            max_prof_str = "UNLIMITED" if unbounded_up else f"{max_prof:+,.2f}"
            max_loss_str = "UNLIMITED" if unbounded_dn else f"{min_loss:+,.2f}"
            rr_str = "∞ (UNCAPPED)" if unbounded_up else f"{(abs(max_prof / min_loss) if abs(min_loss) > 1e-6 else 0.0):.2f} : 1"

            sign_changes = np.where(np.diff(np.sign(expiry_pnl)))[0]
            be_points = [
                spots[i] - expiry_pnl[i] * (spots[i + 1] - spots[i]) / (expiry_pnl[i + 1] - expiry_pnl[i])
                for i in sign_changes
                if abs(expiry_pnl[i + 1] - expiry_pnl[i]) > 1e-9
            ]
            be_display = " / ".join([f"{b:,.1f}" for b in be_points]) if be_points else "N/A"

            z_grid = np.linspace(-3.5, 3.5, 1000)
            sim_terminal = spot_now * np.exp((r_strat - 0.5 * iv_strat**2) * T_strat + iv_strat * np.sqrt(T_strat) * z_grid)
            weights = norm.pdf(z_grid)
            weights /= np.sum(weights)
            pop_pct = float(np.sum(weights[calculate_strategy_payoff(strategy, sim_terminal, strike_1, premium_1, k2_arg, premium_2) > 0]) * 100.0)

            sk1, sk2, sk3, sk4, sk5, sk6 = st.columns(6)
            with sk1:
                render_kpi_card("Max Profit", max_prof_str, "UPSIDE CAP", "#00F5D4")
            with sk2:
                render_kpi_card("Max Loss", max_loss_str, "DOWNSIDE RISK", "#FF2A6D", "rgba(255, 42, 109, 0.15)")
            with sk3:
                render_kpi_card("Reward / Risk", rr_str, "ASYMMETRY", "#00BBF9", "rgba(0, 187, 249, 0.15)")
            with sk4:
                render_kpi_card("NET CREDIT" if net_cost < 0 else "NET DEBIT", f"{abs(net_cost * lots):,.2f}", "ENTRY CASHFLOW", "#00F5D4" if net_cost < 0 else "#FFB703", "rgba(255, 183, 3, 0.15)")
            with sk5:
                render_kpi_card("Breakeven(s)", be_display, "EXPIRY ZERO-P&L", "#8B5CF6", "rgba(139, 92, 246, 0.16)")
            with sk6:
                render_kpi_card("Prob. of Profit", f"{pop_pct:.1f}%", "LOGNORMAL POP", "#00F5D4" if pop_pct >= 50 else "#FFB703")

            sc1, sc2 = st.columns(2)
            with sc1:
                fig_pay = go.Figure()
                fig_pay.add_trace(go.Scatter(x=spots, y=np.where(expiry_pnl >= 0, expiry_pnl, 0.0), name="Profit Zone", line=dict(width=0), fill="tozeroy", fillcolor="rgba(0, 245, 212, 0.20)", hoverinfo="skip"))
                fig_pay.add_trace(go.Scatter(x=spots, y=np.where(expiry_pnl < 0, expiry_pnl, 0.0), name="Loss Zone", line=dict(width=0), fill="tozeroy", fillcolor="rgba(255, 42, 109, 0.22)", hoverinfo="skip"))
                fig_pay.add_trace(go.Scatter(x=spots, y=expiry_pnl, name="Expiry P&L", line=dict(color="#00F5D4", width=3.8)))
                fig_pay.add_trace(go.Scatter(x=spots, y=t0_pnl, name=f"T+0 BSM P&L ({s_days}d)", line=dict(color="#00BBF9", width=2.8, dash="dash")))
                fig_pay.add_hline(y=0, line_color="#94A3B8", line_width=1.5)
                fig_pay.add_vline(x=spot_now, line_dash="dot", line_color="#FFB703", annotation_text="Spot")
                st.plotly_chart(style_plotly_fig(fig_pay, f"{strategy} — Expiration vs. T+0 Payoff Diagram", "Underlying Price", "Net P&L"), use_container_width=True)

            with sc2:
                net_g = get_strategy_net_greeks(strategy, spots, strike_1, k2_arg, T_strat, r_strat, iv_strat, lots)
                fig_ng = make_subplots(specs=[[{"secondary_y": True}]])
                fig_ng.add_trace(go.Scatter(x=spots, y=net_g["Delta"], name="Net Delta", line=dict(color="#00F5D4", width=3.2)), secondary_y=False)
                fig_ng.add_trace(go.Scatter(x=spots, y=net_g["Vega"], name="Net Vega", line=dict(color="#00BBF9", width=2.8)), secondary_y=True)
                fig_ng.add_trace(go.Scatter(x=spots, y=net_g["Theta"], name="Net Theta", line=dict(color="#FF2A6D", width=2.8)), secondary_y=True)
                fig_ng = style_plotly_fig(fig_ng, "Portfolio Net Greeks Sensitivity Profile", "Underlying Price", "Net Delta")
                fig_ng.update_yaxes(title_text="Net Vega / Theta", secondary_y=True)
                st.plotly_chart(fig_ng, use_container_width=True)

            sc3, sc4 = st.columns(2)
            with sc3:
                fig_evo = go.Figure()
                fig_evo.add_trace(go.Scatter(x=spots, y=t0_pnl, name=f"T+0 ({s_days} DTE)", line=dict(color="#8B5CF6", width=2.6)))
                fig_evo.add_trace(go.Scatter(x=spots, y=t50_pnl, name="50% Time Elapsed", line=dict(color="#00BBF9", width=2.8)))
                fig_evo.add_trace(go.Scatter(x=spots, y=t25_pnl, name="75% Time Elapsed", line=dict(color="#FFB703", width=2.8)))
                fig_evo.add_trace(go.Scatter(x=spots, y=expiry_pnl, name="Expiry (0 DTE)", line=dict(color="#00F5D4", width=3.6)))
                st.plotly_chart(style_plotly_fig(fig_evo, "P&L Convergence Across Time Decay Stages", "Underlying Price", "P&L"), use_container_width=True)

            with sc4:
                shocks_pct = [-15, -10, -5, 0, 5, 10, 15]
                shock_spots = np.array([spot_now * (1 + s / 100.0) for s in shocks_pct])
                shock_exp = calculate_strategy_payoff(strategy, shock_spots, strike_1, premium_1, k2_arg, premium_2) * lots
                shock_t0 = get_bsm_t0_strategy_value(strategy, shock_spots, strike_1, k2_arg, T_strat, r_strat, iv_strat, net_cost, lots)
                fig_sb = go.Figure()
                fig_sb.add_trace(go.Bar(x=[f"{s:+d}%" for s in shocks_pct], y=shock_exp, name="Expiry P&L", marker_color=["#00F5D4" if v >= 0 else "#FF2A6D" for v in shock_exp]))
                fig_sb.add_trace(go.Scatter(x=[f"{s:+d}%" for s in shocks_pct], y=shock_t0, name="T+0 P&L", mode="lines+markers", line=dict(color="#00BBF9", width=3)))
                st.plotly_chart(style_plotly_fig(fig_sb, "Discrete Spot Shock Payoff Ladder", "Spot Move (%)", "Strategy P&L"), use_container_width=True)

        except Exception as e:
            st.error(f"Strategy error: {e}")


# ==================================================
# PAGE 3: 03 / RISK COMMAND
# ==================================================
elif page == "03 · Risk & VaR Command":
    render_page_header(
        "03 / RISK COMMAND",
        "Portfolio VaR & Tail-Risk Intelligence",
        "Run empirical Historical VaR/CVaR and Parametric VaR on live NSE index/stock returns or custom return series.",
    )

    rc1, rc2, rc3 = st.columns([1.1, 1.0, 1.3])
    with rc1:
        portfolio_value = st.number_input("Portfolio Net Asset Value (₹)", min_value=1000.0, value=2500000.0, step=100000.0)
    with rc2:
        confidence = st.selectbox("Primary Confidence Level", [0.95, 0.99], format_func=lambda x: f"{int(x * 100)}% Confidence")
    with rc3:
        data_source = st.selectbox(
            "Return Series Source",
            [
                "Live NSE: NIFTY 50 (6M Daily)",
                "Live NSE: BANK NIFTY (6M Daily)",
                "Live NSE: RELIANCE.NS (6M Daily)",
                "Built-in Sample Returns (60D)",
                "Custom Comma-Separated Returns (%)",
            ],
        )

    returns = np.array([])
    if data_source.startswith("Live NSE:"):
        ticker_map = {
            "Live NSE: NIFTY 50 (6M Daily)": "^NSEI",
            "Live NSE: BANK NIFTY (6M Daily)": "^NSEBANK",
            "Live NSE: RELIANCE.NS (6M Daily)": "RELIANCE.NS",
        }
        try:
            live_d = fetch_nse_spot_and_returns(ticker_map[data_source], period="6mo")
            returns = live_d["returns"]
        except Exception as e:
            st.warning(f"Live fetch fallback ({e}). Using built-in sample returns.")
            data_source = "Built-in Sample Returns (60D)"

    if data_source == "Built-in Sample Returns (60D)":
        returns = np.array(
            [
                -0.025, -0.018, -0.012, -0.009, -0.005, 0.002, 0.004, 0.007, 0.009, 0.012,
                0.015, -0.008, 0.006, -0.014, 0.011, 0.003, -0.004, 0.018, -0.020, 0.005,
                0.008, -0.006, 0.010, -0.011, 0.013, 0.002, -0.003, 0.016, -0.007, 0.004,
                -0.031, 0.014, -0.016, 0.009, 0.006, -0.002, 0.011, -0.019, 0.021, -0.004,
            ]
        )
    elif data_source == "Custom Comma-Separated Returns (%)":
        raw_txt = st.text_area("Enter daily returns in % (comma-separated)", "-2.8, -1.5, -0.9, 0.4, 1.1, 1.6, -0.6, 0.8, -3.2, 1.4")
        try:
            returns = np.array([float(x.strip()) / 100.0 for x in raw_txt.split(",") if x.strip()])
        except ValueError:
            st.error("Invalid numeric format.")

    if len(returns) >= 2:
        hist_95 = historical_var_cvar(returns, portfolio_value, 0.95)
        hist_99 = historical_var_cvar(returns, portfolio_value, 0.99)
        param_sel = parametric_var_cvar(returns, portfolio_value, confidence)
        hist_sel = historical_var_cvar(returns, portfolio_value, confidence)

        daily_vol = param_sel["Volatility"]
        ann_vol = daily_vol * np.sqrt(252)
        sharpe = (param_sel["Mean Return"] * 252) / ann_vol if ann_vol > 1e-8 else 0.0

        render_ticker_bar(
            [
                ("SOURCE", data_source.upper(), "#00F5D4"),
                ("OBSERVATIONS", f"{len(returns)} DAYS", "#E2E8F0"),
                ("DAILY VOL", f"{daily_vol * 100:.2f}%", "#FFB703"),
                ("ANN. VOL", f"{ann_vol * 100:.2f}%", "#8B5CF6"),
            ]
        )

        rk1, rk2, rk3, rk4, rk5, rk6 = st.columns(6)
        with rk1:
            render_kpi_card("95% Hist. VaR", f"₹{hist_95['VaR']:,.0f}", f"{(hist_95['VaR']/portfolio_value*100):.2f}% OF NAV", "#FFB703", "rgba(255, 183, 3, 0.15)")
        with rk2:
            render_kpi_card("99% Hist. VaR", f"₹{hist_99['VaR']:,.0f}", f"{(hist_99['VaR']/portfolio_value*100):.2f}% TAIL", "#FF2A6D", "rgba(255, 42, 109, 0.16)")
        with rk3:
            render_kpi_card(f"{int(confidence*100)}% CVaR", f"₹{hist_sel['CVaR']:,.0f}", "EXPECTED SHORTFALL", "#FF2A6D", "rgba(255, 42, 109, 0.16)")
        with rk4:
            render_kpi_card(f"{int(confidence*100)}% Param VaR", f"₹{param_sel['VaR']:,.0f}", "NORMAL Z-SCORE", "#00BBF9", "rgba(0, 187, 249, 0.15)")
        with rk5:
            render_kpi_card("Annualized Vol", f"{ann_vol*100:.2f}%", f"DAILY σ: {daily_vol*100:.2f}%", "#8B5CF6", "rgba(139, 92, 246, 0.16)")
        with rk6:
            render_kpi_card("Sharpe Ratio", f"{sharpe:+.2f}", "ANNUALIZED", "#00F5D4" if sharpe >= 0 else "#FF2A6D")

        r_row1_c1, r_row1_c2 = st.columns([1.25, 1.0])
        with r_row1_c1:
            pnl_dist = returns * portfolio_value
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(x=pnl_dist, nbinsx=24, name="Daily P&L", marker=dict(color="rgba(0, 187, 249, 0.65)", line=dict(color="#38BDF8", width=1.2))))
            if len(pnl_dist) >= 4 and np.std(pnl_dist) > 1e-6:
                kde = gaussian_kde(pnl_dist)
                x_kde = np.linspace(np.min(pnl_dist) * 1.15, np.max(pnl_dist) * 1.15, 160)
                bin_w = (np.max(pnl_dist) - np.min(pnl_dist)) / 24.0
                fig_dist.add_trace(go.Scatter(x=x_kde, y=kde(x_kde) * len(pnl_dist) * bin_w, name="KDE Density", line=dict(color="#00F5D4", width=3.2)))
            fig_dist.add_vline(x=-hist_95["VaR"], line_dash="dash", line_color="#FFB703", annotation_text="95% VaR")
            fig_dist.add_vline(x=-hist_99["VaR"], line_dash="dash", line_color="#FF2A6D", annotation_text="99% VaR")
            st.plotly_chart(style_plotly_fig(fig_dist, "Return P&L Distribution & Left-Tail VaR Cutoffs", "Daily Portfolio P&L (₹)", "Count"), use_container_width=True)

        with r_row1_c2:
            horizons = [1, 5, 10]
            h_labels = ["1-Day", "5-Day (1W)", "10-Day (2W)"]
            fig_hor = go.Figure()
            fig_hor.add_trace(go.Bar(x=h_labels, y=[hist_sel["VaR"] * np.sqrt(h) for h in horizons], name="Historical VaR", marker_color="#00BBF9"))
            fig_hor.add_trace(go.Bar(x=h_labels, y=[param_sel["VaR"] * np.sqrt(h) for h in horizons], name="Parametric VaR", marker_color="#8B5CF6"))
            fig_hor.add_trace(go.Bar(x=h_labels, y=[hist_sel["CVaR"] * np.sqrt(h) for h in horizons], name="Historical CVaR", marker_color="#FF2A6D"))
            fig_hor.update_layout(barmode="group")
            st.plotly_chart(style_plotly_fig(fig_hor, "Multi-Horizon √T Risk Scaling", "Holding Horizon", "Tail Loss (₹)"), use_container_width=True)

        equity_curve = portfolio_value * np.cumprod(1.0 + returns)
        running_peak = np.maximum.accumulate(equity_curve)
        drawdown_pct = ((equity_curve - running_peak) / running_peak) * 100.0
        fig_dd = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.62, 0.38])
        fig_dd.add_trace(go.Scatter(x=np.arange(1, len(returns) + 1), y=equity_curve, name="Portfolio Equity (₹)", line=dict(color="#00F5D4", width=3.2), fill="tozeroy", fillcolor="rgba(0, 245, 212, 0.10)"), row=1, col=1)
        fig_dd.add_trace(go.Scatter(x=np.arange(1, len(returns) + 1), y=drawdown_pct, name="Drawdown (%)", line=dict(color="#FF2A6D", width=2.5), fill="tozeroy", fillcolor="rgba(255, 42, 109, 0.22)"), row=2, col=1)
        fig_dd = style_plotly_fig(fig_dd, "Portfolio Equity Trajectory & Underwater Drawdown", "Trading Day", "NAV (₹)", height=450)
        st.plotly_chart(fig_dd, use_container_width=True)


# ==================================================
# PAGE 4: 04 / SCENARIO SIMULATOR
# ==================================================
elif page == "04 · Scenario Stress Lab":
    render_page_header(
        "04 / SCENARIO SIMULATOR",
        "Multi-Factor Portfolio & Derivatives Stress Lab",
        "Interactive spot, volatility, interest rate, and time-decay shock simulator alongside historical crisis benchmarks.",
    )

    top_c1, top_c2, top_c3, top_c4 = st.columns(4)
    with top_c1:
        stress_nav = st.number_input("Portfolio Capital Base (₹)", min_value=1000.0, value=2500000.0, step=100000.0)
    with top_c2:
        ref_spot = st.number_input("Reference Option Spot", min_value=1.0, value=100.0, step=1.0)
    with top_c3:
        ref_strike = st.number_input("Reference Option Strike", min_value=1.0, value=100.0, step=1.0)
    with top_c4:
        ref_contracts = st.number_input("Protective Put Contracts", min_value=1, value=250, step=10)

    sl1, sl2, sl3, sl4 = st.columns(4)
    with sl1:
        spot_shock_pct = st.slider("Spot Price Shock (%)", -40, 40, -12, step=1)
    with sl2:
        iv_shock_pct = st.slider("Implied Volatility Shock (%)", -50, 150, 45, step=5)
    with sl3:
        rate_shock_bps = st.slider("Interest Rate Shift (bps)", -200, 300, 50, step=25)
    with sl4:
        days_forward = st.slider("Time Decay Forward (Days)", 0, 29, 7, step=1)

    base_T, base_r, base_iv = 30.0 / 365.0, 0.065, 0.20
    stressed_spot = ref_spot * (1.0 + spot_shock_pct / 100.0)
    stressed_iv = max(0.02, base_iv * (1.0 + iv_shock_pct / 100.0))
    stressed_r = max(0.0, base_r + rate_shock_bps / 10000.0)
    stressed_T = max(1e-4, (30.0 - days_forward) / 365.0)

    custom_lin = stress_test(stress_nav, {"Custom Shock": spot_shock_pct / 100.0})["Custom Shock"]
    base_opt = black_scholes(ref_spot, ref_strike, base_T, base_r, base_iv, "put")
    stressed_opt = black_scholes(stressed_spot, ref_strike, stressed_T, stressed_r, stressed_iv, "put")
    hedge_pnl = (stressed_opt - base_opt) * ref_contracts
    net_stressed_pnl = custom_lin["Portfolio P&L"] + hedge_pnl

    sk_1, sk_2, sk_3, sk_4 = st.columns(4)
    with sk_1:
        render_kpi_card("Unhedged Linear P&L", f"₹{custom_lin['Portfolio P&L']:+,.0f}", f"{spot_shock_pct:+d}% SPOT SHOCK", "#00F5D4" if custom_lin["Portfolio P&L"] >= 0 else "#FF2A6D")
    with sk_2:
        render_kpi_card("Put Hedge P&L", f"₹{hedge_pnl:+,.0f}", f"IV {base_iv*100:.0f}% → {stressed_iv*100:.0f}%", "#00BBF9" if hedge_pnl >= 0 else "#FFB703")
    with sk_3:
        render_kpi_card("Net Hedged P&L", f"₹{net_stressed_pnl:+,.0f}", f"FINAL NAV: ₹{stress_nav + net_stressed_pnl:,.0f}", "#00F5D4" if net_stressed_pnl >= 0 else "#FF2A6D")
    with sk_4:
        st_d = calculate_greeks(stressed_spot, ref_strike, stressed_T, stressed_r, stressed_iv, "put")["Delta"]
        render_kpi_card("Stressed Put Delta", f"{st_d:+.3f}", "HEDGE CONVEXITY", "#8B5CF6")

    st_c1, st_c2 = st.columns(2)
    with st_c1:
        spot_shocks_grid = [-30, -20, -10, 0, 10, 20, 30]
        iv_shocks_grid = [-40, 0, 40, 80, 120]
        heat_z, heat_text = [], []
        for iv_s in iv_shocks_grid:
            row_z, row_t = [], []
            iv_val = max(0.02, base_iv * (1.0 + iv_s / 100.0))
            for sp_s in spot_shocks_grid:
                sp_val = ref_spot * (1.0 + sp_s / 100.0)
                tot_k = (stress_nav * (sp_s / 100.0) + (black_scholes(sp_val, ref_strike, stressed_T, stressed_r, iv_val, "put") - base_opt) * ref_contracts) / 1000.0
                row_z.append(tot_k)
                row_t.append(f"₹{tot_k:+.0f}K")
            heat_z.append(row_z)
            heat_text.append(row_t)

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=heat_z,
                x=[f"{s:+d}%" for s in spot_shocks_grid],
                y=[f"{v:+d}% IV" for v in iv_shocks_grid],
                text=heat_text,
                texttemplate="%{text}",
                textfont=dict(family="JetBrains Mono", size=13, color="#FFFFFF"),
                colorscale=[[0.0, "#FF2A6D"], [0.45, "#1E293B"], [0.55, "#0F172A"], [1.0, "#00F5D4"]],
                zmid=0,
            )
        )
        st.plotly_chart(style_plotly_fig(fig_hm, "2D Spot × Volatility Shock Matrix (₹K)", "Spot Shock", "IV Shock"), use_container_width=True)

    with st_c2:
        crisis_cases = [
            ("2008 GFC Shock", -0.25, 1.20),
            ("2020 COVID Crash", -0.30, 1.50),
            ("Flash Correction", -0.12, 0.55),
            ("IV Crush", 0.04, -0.45),
            ("Liquidity Melt-Up", 0.15, -0.25),
        ]
        unhedged_vals = [stress_nav * x[1] for x in crisis_cases]
        hedged_vals = [
            stress_nav * sp_sh + (black_scholes(ref_spot * (1.0 + sp_sh), ref_strike, base_T, base_r, max(0.02, base_iv * (1.0 + iv_sh)), "put") - base_opt) * ref_contracts
            for _, sp_sh, iv_sh in crisis_cases
        ]
        fig_cr = go.Figure()
        fig_cr.add_trace(go.Bar(x=[x[0] for x in crisis_cases], y=unhedged_vals, name="Unhedged", marker_color="#FF2A6D"))
        fig_cr.add_trace(go.Bar(x=[x[0] for x in crisis_cases], y=hedged_vals, name="Put-Hedged", marker_color="#00F5D4"))
        fig_cr.update_layout(barmode="group")
        st.plotly_chart(style_plotly_fig(fig_cr, "Historical Market Regime Benchmarks", "Scenario", "Portfolio P&L (₹)"), use_container_width=True)

    std_results = stress_test(stress_nav, DEFAULT_STRESS_SCENARIOS)
    st_rows = [
        f"<tr><td>{sc}</td><td>{d['Market Shock (%)']:+.1f}%</td><td><span class='{'pill-pos' if d['Portfolio P&L']>=0 else 'pill-neg'}'>₹{d['Portfolio P&L']:+,.2f}</span></td><td>₹{d['Portfolio Value']:,.2f}</td></tr>"
        for sc, d in std_results.items()
    ]
    st.markdown(
        f"""
        <div class="quant-table-wrap">
            <table class="quant-table">
                <thead><tr><th>Scenario</th><th>Market Shock</th><th>Estimated P&L</th><th>Post-Shock NAV</th></tr></thead>
                <tbody>{"".join(st_rows)}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================================================
# PAGE 5: 05 / BREAKING NEWS WIRE
# ==================================================
elif page == "05 · Breaking News Wire":
    render_news_terminal(render_page_header)


# ==================================================
# PAGE 6: 06 / 22-STRATEGY BACKTEST LAB
# ==================================================
elif page == "06 · 22-Strategy Backtest Lab":
    render_strategy_lab(render_page_header, render_kpi_card, style_plotly_fig)