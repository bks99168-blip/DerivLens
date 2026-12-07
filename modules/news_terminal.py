"""Live Indian Market Breaking News Terminal (Parallel RSS Aggregator)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from email.utils import parsedate_to_datetime
import html
import re
import requests
import streamlit as st

RSS_FEEDS = [
    ("LiveMint Markets", "https://www.livemint.com/rss/markets", "Indices & F&O"),
    ("LiveMint Companies", "https://www.livemint.com/rss/companies", "Stocks & Earnings"),
    ("Economic Times Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "Indices & F&O"),
    ("Economic Times Stocks", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms", "Stocks & Earnings"),
    ("Moneycontrol Top News", "https://www.moneycontrol.com/rss/MCtopnews.xml", "RBI & Macro"),
    ("Moneycontrol Market Reports", "https://www.moneycontrol.com/rss/marketreports.xml", "Indices & F&O"),
]

BULLISH_WORDS = {"jump", "jumps", "surge", "surges", "rally", "gain", "gains", "high", "upgrade", "profit", "boom", "bull"}
BEARISH_WORDS = {"fall", "falls", "crash", "plunge", "plunges", "drop", "drops", "slump", "loss", "downgrade", "sell-off", "bear", "cut"}


def _clean_html(raw: str) -> str:
    text = re.sub(r"<[^>]+>", "", raw or "")
    return html.unescape(text).strip()


def _tag_sentiment(title: str) -> tuple[str, str]:
    tokens = set(re.findall(r"[a-z\-]+", title.lower()))
    if tokens & BULLISH_WORDS:
        return "BULLISH", "#00F5D4"
    if tokens & BEARISH_WORDS:
        return "BEARISH", "#FF2A6D"
    return "FLASH", "#00BBF9"


def _fetch_single_feed(feed_tuple: tuple[str, str, str]) -> list[dict]:
    source, url, category = feed_tuple
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    items = []
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for item in root.findall(".//item")[:15]:
            title = _clean_html(item.findtext("title", ""))
            link = (item.findtext("link", "") or "").strip()
            desc = _clean_html(item.findtext("description", ""))[:220]
            pub_raw = item.findtext("pubDate", "")
            try:
                dt = parsedate_to_datetime(pub_raw)
                ts_epoch = dt.timestamp()
                time_str = dt.strftime("%d %b · %H:%M")
            except Exception:
                ts_epoch = 0.0
                time_str = "LIVE"
            if title:
                tag, color = _tag_sentiment(title)
                items.append({
                    "source": source,
                    "category": category,
                    "title": title,
                    "summary": desc,
                    "link": link,
                    "time": time_str,
                    "epoch": ts_epoch,
                    "tag": tag,
                    "color": color,
                })
    except Exception:
        pass
    return items


@st.cache_data(ttl=25, show_spinner=False)
def fetch_all_market_news() -> list[dict]:
    all_news = []
    with ThreadPoolExecutor(max_workers=len(RSS_FEEDS)) as pool:
        for batch in pool.map(_fetch_single_feed, RSS_FEEDS):
            all_news.extend(batch)
    all_news.sort(key=lambda x: x["epoch"], reverse=True)
    return all_news


def render_news_terminal(render_page_header):
    render_page_header(
        "05 / REAL-TIME WIRE",
        "Breaking Market & F&O News Terminal",
        "Low-latency parallel RSS news wire aggregating LiveMint, Economic Times, and Moneycontrol headlines.",
    )

    c1, c2, c3, c4 = st.columns([1.4, 1.0, 0.8, 0.8])
    with c1:
        query = st.text_input("Filter by Ticker or Keyword", placeholder="e.g. NIFTY, RBI, Reliance, Bank, IT...")
    with c2:
        cat_filter = st.selectbox("Desk Channel", ["All Wires", "Indices & F&O", "Stocks & Earnings", "RBI & Macro"])
    with c3:
        sent_filter = st.selectbox("Sentiment Tag", ["All", "BULLISH", "BEARISH", "FLASH"])
    with c4:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("⚡ REFRESH WIRE", use_container_width=True):
            fetch_all_market_news.clear()

    news_items = fetch_all_market_news()

    if cat_filter != "All Wires":
        news_items = [n for n in news_items if n["category"] == cat_filter]
    if sent_filter != "All":
        news_items = [n for n in news_items if n["tag"] == sent_filter]
    if query.strip():
        q_low = query.strip().lower()
        news_items = [n for n in news_items if q_low in n["title"].lower() or q_low in n["summary"].lower()]

    st.caption(f"Showing **{len(news_items)}** live headlines · Last polled: **{datetime.now().strftime('%H:%M:%S')}**")

    if not news_items:
        st.warning("No headlines matched your filter or RSS feeds are temporarily unreachable.")
        return

    for item in news_items[:35]:
        st.markdown(
            f"""
            <div style="background:rgba(15,23,42,0.82); border:1px solid rgba(56,189,248,0.22);
                        border-left:4px solid {item['color']}; border-radius:12px; padding:14px 18px; margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                    <span style="font-family:'JetBrains Mono',monospace; font-size:0.88rem; color:#94A3B8; font-weight:700;">
                        {item['time']} &nbsp;|&nbsp; <span style="color:#38BDF8;">{item['source']}</span> &nbsp;|&nbsp; {item['category']}
                    </span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:0.82rem; font-weight:800;
                                 color:{item['color']}; background:{item['color']}20; border:1px solid {item['color']}55;
                                 padding:2px 10px; border-radius:999px;">
                        {item['tag']}
                    </span>
                </div>
                <a href="{item['link']}" target="_blank" style="text-decoration:none; color:#F8FAFC; font-size:1.18rem; font-weight:700;">
                    {item['title']} ↗
                </a>
                <div style="color:#CBD5E1; font-size:0.98rem; margin-top:5px;">
                    {item['summary']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )