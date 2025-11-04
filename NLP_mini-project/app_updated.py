from typing import List, Tuple
import os
import json
import math
import time
import requests
import datetime as dt
import tempfile
from typing import List, Tuple
from collections import Counter

import pandas as pd
import numpy as np
import streamlit as st
import yfinance as yf
from pathlib import Path

# --- NLP (VADER sentiment for headlines) ---
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# --- Plots ---
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Create data directory if it doesn't exist
data_dir = Path('C:/NLP_Updated/NLP_mini-project/data')
data_dir.mkdir(exist_ok=True)

# -----------------------------
# 0) STREAMLIT CONFIG (MUST BE FIRST)
# -----------------------------
st.set_page_config(page_title="News Sentiment Analysis", page_icon="📰", layout="wide")

# -----------------------------
# 1) NLTK Setup
# -----------------------------
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon")
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    return SentimentIntensityAnalyzer()

sia = download_nltk_data()

# -----------------------------
# 2) Config Variables
# -----------------------------
st.title("📰 Stock News Sentiment & Price Analysis Tool")
st.caption("Analyze stock prices → news sentiment → correlation between sentiment and price movements")

# Put your NewsData.io API key here or set as env var NEWSDATA_API_KEY
NEWSDATA_API_KEY = os.getenv("NEWSDATA_API_KEY", "pub_764507e7b8e31f15367986a0b1cd14b6c161e")

YF_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"

# -----------------------------
# 3) Helper Functions
# -----------------------------
@st.cache_data(ttl=3600)
def yahoo_search_symbols(query: str, count: int = 8) -> List[Tuple[str, str]]:
    """
    Use Yahoo Finance public search to suggest tickers for a company name.
    Returns list of (symbol, shortname).
    """
    if not query:
        return []
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        r = requests.get(YF_SEARCH_URL, params={"q": query, "quotesCount": count}, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
        out = []
        for q in data.get("quotes", []):
            sym = q.get("symbol")
            name = q.get("shortname") or q.get("longname") or q.get("symbol")
            if sym:
                out.append((sym, name))
        return out
    except Exception as e:
        st.warning(f"Search failed: {str(e)}")
        return []


def date_range_for_period(period_label: str) -> Tuple[dt.date, dt.date]:
    """
    Given 'Previous Day', 'Previous Week', 'Previous Month' → return (start_date, end_date) inclusive.
    Uses local timezone date boundaries.
    """
    today = dt.date.today()
    if period_label == "Previous Day":
        end_date = today - dt.timedelta(days=1)
        start_date = end_date
    elif period_label == "Previous Week":
        # last 7 trading-ish days ending yesterday
        end_date = today - dt.timedelta(days=1)
        start_date = end_date - dt.timedelta(days=6)
    else:  # "Previous Month"
        end_date = today - dt.timedelta(days=1)
        start_date = end_date - dt.timedelta(days=29)
    return start_date, end_date


def build_smart_search_query(ticker: str, company_name: str = None) -> str:
    """
    Build a more targeted search query for financial news
    """
    # Clean ticker
    base_ticker = ticker.replace(".BO", "").replace(".NS", "").replace(".L", "")
    
    # Company-specific mappings for better search
    company_mappings = {
        "RELIANCE": "Reliance Industries Limited stock",
        "TCS": "Tata Consultancy Services stock",
        "INFY": "Infosys Limited stock", 
        "HDFCBANK": "HDFC Bank stock",
        "AAPL": "Apple Inc stock",
        "MSFT": "Microsoft Corporation stock",
        "TSLA": "Tesla Inc stock",
        "GOOGL": "Google Alphabet stock",
        "META": "Meta Facebook stock",
        "AMZN": "Amazon stock"
    }
    
    # Use specific mapping if available
    if base_ticker.upper() in company_mappings:
        return company_mappings[base_ticker.upper()]
    
    # Fallback: try to construct a good query
    if company_name and "(" in company_name:
        # Extract company name from "Apple Inc (AAPL)" format
        clean_name = company_name.split("(")[0].strip()
        return f"{clean_name} stock earnings"
    
    # Generic fallback
    return f"{base_ticker} stock market"


def fetch_news_headlines(company_name_or_ticker: str, start_date: dt.date, end_date: dt.date, max_results: int = 25) -> pd.DataFrame:
    """
    Fetch recent news headlines for a company using NewsData.io API.
    Uses smart search queries to get finance-related news only.
    """
    search_query = build_smart_search_query(company_name_or_ticker)
    
    if not NEWSDATA_API_KEY or len(NEWSDATA_API_KEY) < 30:
        st.error("❌ No valid API key found. Please provide a NewsData.io API key.")
        return pd.DataFrame()

    try:
        url = "https://newsdata.io/api/1/news"
        params = {
            "apikey": NEWSDATA_API_KEY,
            "q": search_query,
            "language": "en",
            "category": "business",
            "size": min(max_results, 10)
        }
        
        st.info(f"🔍 Searching for news about {search_query}")
        resp = requests.get(url, params=params, timeout=10)
        
        # Handle specific API errors
        if resp.status_code == 422:
            st.error("❌ API Error: Invalid parameters")
            return pd.DataFrame()
        elif resp.status_code == 429:
            st.error("❌ API rate limit exceeded. Please try again later.")
            return pd.DataFrame()
        
        resp.raise_for_status()
        data = resp.json()

        if "results" not in data or not data["results"]:
            st.warning(f"📰 No business news found for '{search_query}'.")
            return pd.DataFrame()

        # Filter and score headlines
        filtered_rows = []
        ticker_clean = company_name_or_ticker.replace(".BO", "").replace(".NS", "").upper()
        
        for r in data["results"]:
            title = r.get("title", "").strip()
            description = r.get("description", "")
            pub_date = r.get("pubDate")
            
            if not title or len(title) < 10:
                continue
                
            # Parse publication date
            try:
                parsed_date = pd.to_datetime(pub_date).date()
                # Only include news within the requested date range
                if parsed_date < start_date or parsed_date > end_date:
                    continue
            except:
                continue

            # Check if headline is finance-related
            title_upper = title.upper()
            desc_upper = description.upper() if description else ""
            combined_text = f"{title_upper} {desc_upper}"
            
            finance_keywords = [
                "STOCK", "SHARE", "EARNINGS", "REVENUE", "PROFIT", "QUARTER", 
                "FINANCIAL", "MARKET", "TRADING", "INVESTOR", "ANALYST", 
                "PRICE", "IPO", "DIVIDEND", "BUYBACK", "ACQUISITION"
            ]
            
            is_relevant = False
            
            # Check finance keywords
            if any(keyword in combined_text for keyword in finance_keywords):
                is_relevant = True
            
            # Check major company context
            if ticker_clean in ["RELIANCE", "TCS", "INFY", "AAPL", "MSFT", "TSLA"]:
                is_relevant = True
                
            # Check irrelevant keywords
            irrelevant_keywords = [
                "PYRAMID SCHEME", "MLM", "SCAM", "FRAUD", "PERSONAL", 
                "RELATIONSHIP", "DATING", "HEALTH", "MEDICAL"
            ]
            if any(irrelevant in combined_text for irrelevant in irrelevant_keywords):
                continue
            
            if not is_relevant:
                continue
                
            # Parse publication date
            pub_date = r.get("pubDate")
            try:
                parsed_date = pd.to_datetime(pub_date).date()
            except:
                parsed_date = dt.date.today()
                
            filtered_rows.append({
                "date": parsed_date,
                "title": title,
                "link": r.get("link") or "#",
                "source_id": r.get("source_id") or "Unknown",
                "description": description[:200] + "..." if description else ""
            })

        if not filtered_rows:
            st.warning("📰 No finance-related news found for the specified period.")
            return pd.DataFrame()

        df_news = pd.DataFrame(filtered_rows)
        df_news = score_headline_sentiment(df_news)
        st.success(f"📰 Found {len(df_news)} finance-related headlines")
        return df_news

    except Exception as e:
        st.error(f"❌ Error fetching news: {str(e)}")
        return pd.DataFrame()


def score_headline_sentiment(df_news: pd.DataFrame) -> pd.DataFrame:
    """
    Add VADER polarity scores and a simple label.
    """
    if df_news.empty:
        return df_news.assign(compound=[], sentiment=[])
        
    scores = []
    labels = []
    for t in df_news["title"].fillna(""):
        s = sia.polarity_scores(t)["compound"]
        scores.append(s)
        if s >= 0.2:
            labels.append("Positive")
        elif s <= -0.2:
            labels.append("Negative")
        else:
            labels.append("Neutral")
    df_news["compound"] = scores
    df_news["sentiment"] = labels
    return df_news


def generate_news_summary(df_news: pd.DataFrame, top_n: int = 5) -> dict:
    """
    Generate summary of news headlines including:
    - Top keywords (word frequency)
    - Most common themes
    - Key phrases
    """
    if df_news.empty:
        return {"keywords": [], "themes": [], "summary": "No news data available"}
    
    # Combine all headlines
    all_text = " ".join(df_news["title"].fillna("").tolist())
    
    # Tokenize and filter
    try:
        stop_words = set(stopwords.words('english'))
    except:
        stop_words = set(['the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'is', 'it'])
    
    # Add finance-specific stop words
    stop_words.update(['stock', 'share', 'shares', 'company', 'inc', 'ltd', 'corp'])
    
    try:
        tokens = word_tokenize(all_text.lower())
    except:
        tokens = all_text.lower().split()
    
    # Filter tokens
    words = [w for w in tokens if w.isalnum() and len(w) > 3 and w not in stop_words]
    
    # Get top keywords
    word_freq = Counter(words)
    top_keywords = word_freq.most_common(top_n)
    
    # Identify themes based on keywords
    themes = []
    theme_keywords = {
        "Earnings & Financial Results": ["earnings", "revenue", "profit", "sales", "growth", "quarter", "results"],
        "Stock Performance": ["rise", "surge", "jump", "fall", "drop", "price", "gains", "losses"],
        "Market Analysis": ["analysts", "forecast", "target", "rating", "upgrade", "downgrade"],
        "Business Strategy": ["deal", "partnership", "expansion", "launch", "investment", "acquisition"],
        "Leadership & Management": ["ceo", "executive", "management", "board", "leadership"]
    }
    
    for theme, keywords in theme_keywords.items():
        if any(keyword in words for keyword in keywords):
            themes.append(theme)
    
    # Generate summary text
    total_headlines = len(df_news)
    sentiment_dist = df_news["sentiment"].value_counts()
    dominant_sentiment = sentiment_dist.idxmax() if not sentiment_dist.empty else "Mixed"
    
    summary = f"Analyzed {total_headlines} headlines with predominantly {dominant_sentiment.lower()} sentiment. "
    if top_keywords:
        summary += f"Key topics include: {', '.join([word for word, count in top_keywords[:3]])}."
    
    return {
        "keywords": top_keywords,
        "themes": themes,
        "summary": summary,
        "word_freq": word_freq
    }


def generate_sentiment_report(company_label: str, df_news: pd.DataFrame, period_label: str) -> str:
    """
    Generate a plain English report focused on news sentiment analysis.
    """
    lines = []
    lines.append(f"**News Sentiment Report: {company_label} — {period_label}**")

    if df_news.empty:
        lines.append("• No news headlines found for the selected period.")
        return "\n".join(lines)

    # News + sentiment analysis
    counts = df_news["sentiment"].value_counts(dropna=False).to_dict()
    pos = counts.get("Positive", 0)
    neg = counts.get("Negative", 0)
    neu = counts.get("Neutral", 0)
    total = len(df_news)
    
    lines.append(f"• Found **{total}** relevant news headlines for this period.")
    lines.append(f"• Sentiment breakdown: **{pos}** Positive ({pos/total*100:.1f}%), **{neu}** Neutral ({neu/total*100:.1f}%), **{neg}** Negative ({neg/total*100:.1f}%).")

    # Overall sentiment assessment
    if pos > neg and pos > neu:
        lines.append("• **Overall sentiment: Predominantly Positive** - More positive headlines than negative or neutral.")
    elif neg > pos and neg > neu:
        lines.append("• **Overall sentiment: Predominantly Negative** - More negative headlines than positive or neutral.")
    elif neu >= pos and neu >= neg:
        lines.append("• **Overall sentiment: Mostly Neutral** - Headlines show balanced or mixed sentiment.")
    else:
        lines.append("• **Overall sentiment: Mixed** - No clear sentiment direction in the headlines.")

    # Add sample headlines
    sample_pos = df_news[df_news["sentiment"] == "Positive"]["title"].head(2).tolist()
    sample_neg = df_news[df_news["sentiment"] == "Negative"]["title"].head(2).tolist()
    
    if sample_pos:
        lines.append(f"• **Key positive headline**: '{sample_pos[0]}'")
        if len(sample_pos) > 1:
            lines.append(f"• **Another positive headline**: '{sample_pos[1]}'")
    
    if sample_neg:
        lines.append(f"• **Key negative headline**: '{sample_neg[0]}'")
        if len(sample_neg) > 1:
            lines.append(f"• **Another negative headline**: '{sample_neg[1]}'")
    
    if not sample_pos and not sample_neg:
        sample_neu = df_news[df_news["sentiment"] == "Neutral"]["title"].head(1).tolist()
        if sample_neu:
            lines.append(f"• **Sample headline**: '{sample_neu[0]}'")

    # Sentiment trend analysis (if multiple days)
    if len(df_news) > 3:
        # Calculate average sentiment by date
        daily_sentiment = df_news.groupby('date')['compound'].mean().sort_index()
        if len(daily_sentiment) > 1:
            recent_trend = daily_sentiment.iloc[-3:].mean() if len(daily_sentiment) >= 3 else daily_sentiment.iloc[-1]
            earlier_trend = daily_sentiment.iloc[:-3].mean() if len(daily_sentiment) >= 3 else daily_sentiment.iloc[0]
            
            if recent_trend > earlier_trend + 0.1:
                lines.append("• **Sentiment trend**: Improving - Recent headlines are more positive than earlier ones.")
            elif recent_trend < earlier_trend - 0.1:
                lines.append("• **Sentiment trend**: Declining - Recent headlines are more negative than earlier ones.")
            else:
                lines.append("• **Sentiment trend**: Stable - Consistent sentiment across the period.")

    return "\n".join(lines)


def get_stock_data(ticker: str, period_label: str, retries: int = 3) -> pd.DataFrame:
    """
    Get stock price data from local CSV files with improved error handling.
    """
    try:
        # Try different possible file name formats
        possible_filenames = [
            f"{ticker.replace('.', '_')}_prices.csv",
            f"{ticker}_prices.csv",
            f"{ticker.replace('.BO', '').replace('.NS', '')}_prices.csv"
        ]
        
        csv_path = None
        for filename in possible_filenames:
            test_path = data_dir / filename
            if test_path.exists():
                csv_path = test_path
                break
        
        if csv_path is None:
            raise ValueError(f"No price data file found. Tried: {', '.join(possible_filenames)}")
            
        # Read CSV and process
        df = pd.read_csv(csv_path)
        
        # Handle different date column names
        date_col = None
        for col in df.columns:
            if col.lower() in ['date', 'datetime', 'timestamp']:
                date_col = col
                break
        
        if date_col is None:
            raise ValueError("No date column found in CSV")
        
        # Drop rows with NaN dates
        df = df.dropna(subset=[date_col])
        
        # Parse dates and set index
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col])
        df.set_index(date_col, inplace=True)
        df.index.name = 'Date'
        
        # Remove duplicate columns and standardize names
        df = df.loc[:, ~df.columns.duplicated()]
        
        # Rename columns if they contain ticker symbols
        df.columns = [col.split('.')[-1] if '.' in col else col for col in df.columns]
        
        # Map to standard column names (case-insensitive)
        col_mapping = {}
        for col in df.columns:
            col_upper = col.upper()
            if col_upper in ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME', 'ADJ CLOSE', 'ADJCLOSE']:
                standard_name = col_upper.replace('ADJCLOSE', 'Adj Close').replace('ADJ CLOSE', 'Adj Close')
                standard_name = standard_name.title()
                col_mapping[col] = standard_name
        
        df.rename(columns=col_mapping, inplace=True)
        
        # Verify we have required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}. Available: {df.columns.tolist()}")
        
        # Filter by date period
        today = pd.Timestamp.now()
        if period_label == "Previous Day":
            start_date = today - pd.Timedelta(days=7)  # Get more data for context
        elif period_label == "Previous Week":
            start_date = today - pd.Timedelta(days=14)
        else:  # "Previous Month"
            start_date = today - pd.Timedelta(days=60)
            
        # Filter dates
        df = df[df.index >= start_date]
        
        if df.empty:
            raise ValueError("No data available for the selected period")
        
        # Keep only required columns
        df = df[required_cols]
        
        # Convert to numeric
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Drop rows with NaN values
        df = df.dropna()
        
        # Sort by date
        df = df.sort_index()
        
        return df
            
    except Exception as e:
        st.error(f"❌ Failed to load price data: {str(e)}")
        st.info("💡 Make sure your CSV file has columns: Date, Open, High, Low, Close, Volume")
        return pd.DataFrame()


def display_price_analysis(price_df: pd.DataFrame, company_label: str, period_label: str):
    """
    Display improved price analysis with clear visualizations
    """
    if price_df.empty:
        st.warning("⚠️ No price data available for analysis")
        return
    
    st.markdown(f"## 📈 Stock Price Analysis ({period_label})")
    
    try:
        # Determine currency
        is_indian = company_label.endswith(('.BO', '.NS'))
        currency = "₹" if is_indian else "$"
        
        # Get key price points
        last_price = price_df['Close'].iloc[-1]
        first_price = price_df['Close'].iloc[0]
        period_change = ((last_price - first_price) / first_price) * 100
        
        # Additional metrics
        high_price = price_df['High'].max()
        low_price = price_df['Low'].min()
        avg_price = price_df['Close'].mean()
        volatility = ((high_price - low_price) / avg_price) * 100
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Current Price", f"{currency}{last_price:,.2f}", 
                     f"{period_change:+.2f}%")
        with col2:
            st.metric("Period High", f"{currency}{high_price:,.2f}")
        with col3:
            st.metric("Period Low", f"{currency}{low_price:,.2f}")
        with col4:
            st.metric("Volatility", f"{volatility:.1f}%")
        
        # Price chart
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=price_df.index,
            y=price_df['Close'],
            mode='lines',
            name='Closing Price',
            line=dict(color='#2E86AB', width=2),
            fill='tozeroy',
            fillcolor='rgba(46, 134, 171, 0.1)'
        ))
        
        # Add average line
        fig.add_hline(y=avg_price, line_dash="dash", line_color="orange",
                     annotation_text=f"Avg: {currency}{avg_price:.2f}",
                     annotation_position="right")
        
        fig.update_layout(
            title=f"{company_label} - Price Movement",
            yaxis_title=f"Price ({currency})",
            xaxis_title="Date",
            template="plotly_white",
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Volume analysis
        st.subheader("📊 Trading Volume")
        avg_volume = price_df['Volume'].mean()
        last_volume = price_df['Volume'].iloc[-1]
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Latest Volume", f"{last_volume:,.0f}")
        with col2:
            volume_change = ((last_volume - avg_volume) / avg_volume) * 100
            st.metric("vs Average", f"{volume_change:+.1f}%")
        
        # Volume chart
        vol_fig = go.Figure()
        vol_fig.add_trace(go.Bar(
            x=price_df.index,
            y=price_df['Volume'],
            name='Volume',
            marker_color='lightblue'
        ))
        
        vol_fig.update_layout(
            title="Trading Volume",
            yaxis_title="Volume",
            xaxis_title="Date",
            template="plotly_white",
            height=300
        )
        
        st.plotly_chart(vol_fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error in price analysis: {str(e)}")


# -----------------------------
# 4) UI – Sidebar: Search & Options
# -----------------------------
with st.sidebar:
    st.header("🔍 Search & Options")

    query = st.text_input("Search company or ticker", value="Apple", 
                         help="Try: Apple, Tesla, Microsoft, Reliance")
    
    if query:
        with st.spinner("Searching..."):
            suggestions = yahoo_search_symbols(query)
    else:
        suggestions = []
        
    chosen = st.selectbox(
        "Select symbol",
        options=[f"{sym} — {name}" for sym, name in suggestions] if suggestions else ["No results"],
        index=0 if suggestions else None,
        placeholder="Pick a symbol from search results",
        disabled=not suggestions
    )

    # Default symbols for common searches
    default_symbols = {
        "apple": "AAPL",
        "tesla": "TSLA", 
        "microsoft": "MSFT",
        "reliance": "RELIANCE.BO",
        "infosys": "INFY.BO",
        "tcs": "TCS.BO",
        "hdfc": "HDFCBANK.BO",
        "google": "GOOGL",
        "amazon": "AMZN",
        "meta": "META"
    }
    
    default_symbol = "AAPL"
    if query.lower() in default_symbols:
        default_symbol = default_symbols[query.lower()]
    elif chosen and chosen != "No results":
        default_symbol = chosen.split(" — ")[0]
    
    ticker = st.text_input("Or enter ticker symbol directly", value=default_symbol, 
                          help="Examples: AAPL, MSFT, TSLA, RELIANCE.BO, INFY.BO, TCS.BO")

    period_label = st.radio("Analysis period", ["Previous Day", "Previous Week", "Previous Month"], 
                           index=1, horizontal=True)

    st.markdown("---")
    st.subheader("📰 News Settings")
    news_api_key = st.text_input("NewsData.io API Key", value=NEWSDATA_API_KEY, type="password",
                                help="Get free API key from newsdata.io")
    st.caption("💡 Free tier works fine. Leave empty to use mock data for testing.")

    run_btn = st.button("🚀 Run Complete Analysis", type="primary", use_container_width=True)


# -----------------------------
# 5) Main Application Flow
# -----------------------------
if run_btn:
    if not ticker:
        st.error("❌ Please enter a ticker symbol!")
        st.stop()
        
    # Update API key if provided
    if news_api_key:
        NEWSDATA_API_KEY = news_api_key
    
    with st.spinner("🔄 Running complete analysis..."):
        start_date, end_date = date_range_for_period(period_label)
        st.info(f"📅 Analysis period: {start_date} to {end_date}")

        # Figure out company display label
        company_label = ticker
        try:
            suggestions = yahoo_search_symbols(ticker.replace('.BO', '').replace('.NS', ''))
            if suggestions:
                company_label = f"{suggestions[0][1]} ({ticker})"
        except Exception:
            pass

        # ============ STEP 1: PRICE ANALYSIS ============
        st.markdown("---")
        price_df = get_stock_data(ticker, period_label)
        
        if not price_df.empty:
            display_price_analysis(price_df, company_label, period_label)
        else:
            st.warning("⚠️ Could not load price data. Please check your data files.")
        
        # ============ STEP 2: NEWS SENTIMENT ANALYSIS ============
        st.markdown("---")
        news_query = company_label.split("(")[0].strip() if "(" in company_label else ticker
        df_news = fetch_news_headlines(news_query, start_date, end_date, max_results=20)
        df_news = score_headline_sentiment(df_news) if not df_news.empty else df_news
        
        # ============ STEP 3: SENTIMENT SUMMARY ============
        st.markdown("## 📋 News Sentiment Summary")
        report_md = generate_sentiment_report(company_label, df_news, period_label)
        st.markdown(report_md)
        
        # ============ DETAILED NEWS BREAKDOWN ============
        st.markdown("---")
        st.markdown("## 📰 Detailed News Sentiment Breakdown")
        
        if not df_news.empty:
            col1, col2 = st.columns([1, 2])
            
            with col1:
                # Sentiment pie chart
                sentiment_counts = df_news["sentiment"].value_counts()
                colors = {"Positive": "#28a745", "Neutral": "#6c757d", "Negative": "#dc3545"}
                pie = px.pie(
                    values=sentiment_counts.values, 
                    names=sentiment_counts.index, 
                    title="Sentiment Distribution",
                    color=sentiment_counts.index,
                    color_discrete_map=colors,
                    hole=0.4
                )
                pie.update_layout(template="plotly_white")
                st.plotly_chart(pie, use_container_width=True)
                
                # Metrics
                st.metric("Total Headlines", len(df_news))
                avg_sentiment = df_news["compound"].mean()
                st.metric("Average Sentiment", f"{avg_sentiment:.3f}")

            with col2:
                st.markdown("#### 📌 Recent Headlines")
                for _, row in df_news.head(6).iterrows():
                    sentiment_emoji = {"Positive": "🟢", "Neutral": "🔵", "Negative": "🔴"}
                    icon = sentiment_emoji.get(row["sentiment"], "⚪")
                    
                    st.markdown(f"{icon} **{row['title']}**")
                    st.caption(f"📅 {row['date']} | 📰 {row.get('source_id', 'Unknown')} | "
                             f"Score: {row.get('compound', 0):.3f}")
                    if row.get('link') and row['link'] != "#":
                        st.markdown(f"[🔗 Read more]({row['link']})")
                    st.markdown("---")

            # Sentiment timeline
            if len(df_news) > 1:
                st.markdown("### 📈 Sentiment Timeline")
                
                daily_sentiment = df_news.groupby('date').agg({
                    'compound': 'mean',
                    'sentiment': 'count'
                }).rename(columns={'sentiment': 'count'}).reset_index()
                
                if len(daily_sentiment) > 1:
                    timeline_fig = go.Figure()
                    timeline_fig.add_trace(go.Scatter(
                        x=daily_sentiment['date'],
                        y=daily_sentiment['compound'],
                        mode='lines+markers',
                        name='Daily Avg Sentiment',
                        line=dict(color='purple', width=3),
                        marker=dict(size=10)
                    ))
                    timeline_fig.add_hline(y=0, line_dash="dot", line_color="gray")
                    timeline_fig.update_layout(
                        title="Average Daily Sentiment Score",
                        xaxis_title="Date",
                        yaxis_title="Sentiment Score",
                        template="plotly_white",
                        yaxis=dict(range=[-1, 1]),
                        height=350
                    )
                    st.plotly_chart(timeline_fig, use_container_width=True)

            # Full data table
            with st.expander("📄 View All Headlines Data"):
                display_cols = ["date", "title", "sentiment", "compound", "source_id"]
                available_cols = [col for col in display_cols if col in df_news.columns]
                st.dataframe(df_news[available_cols].sort_values("date", ascending=False), 
                            use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ No news headlines found for analysis")

        # ============ FINAL SUMMARY ============
        st.markdown("---")
        st.markdown("## 🎯 Key Takeaways")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Price Analysis")
            if not price_df.empty:
                last_price = price_df['Close'].iloc[-1]
                first_price = price_df['Close'].iloc[0]
                period_return = ((last_price - first_price) / first_price) * 100
                
                if period_return > 0:
                    st.success(f"✅ Stock gained {period_return:.2f}% in this period")
                else:
                    st.error(f"❌ Stock declined {abs(period_return):.2f}% in this period")
                
                volatility = ((price_df['High'].max() - price_df['Low'].min()) / price_df['Close'].mean()) * 100
                st.info(f"📊 Price volatility: {volatility:.1f}%")
            else:
                st.warning("No price data available")
        
        with col2:
            st.markdown("### 📰 Sentiment Analysis")
            if not df_news.empty:
                sentiment_counts = df_news["sentiment"].value_counts()
                dominant = sentiment_counts.idxmax()
                percentage = (sentiment_counts.max() / len(df_news)) * 100;
                
                sentiment_emoji = {"Positive": "🟢", "Neutral": "🔵", "Negative": "🔴"}
                st.success(f"{sentiment_emoji.get(dominant, '⚪')} {dominant} sentiment dominates "
                          f"({percentage:.0f}% of headlines)")
                
                avg_sent = df_news["compound"].mean()
                st.info(f"📊 Average sentiment score: {avg_sent:.3f}")
            else:
                st.warning("No news data available")

else:
    # ============ LANDING PAGE ============
    st.markdown("## 🎯 Welcome to Stock Analysis Tool")
    
    st.markdown("""
    This comprehensive tool provides **complete stock analysis** combining:
    
    ### ✨ Features:
    """)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **📈 Price Analysis**
        - Historical price trends
        - Trading volume analysis
        - Key price metrics
        - Volatility measurement
        """)
    
    with col2:
        st.markdown("""
        **📰 News Sentiment**
        - VADER sentiment analysis
        - Sentiment distribution
        - Timeline trends
        - Source tracking
        """)
    
    with col3:
        st.markdown("""
        **🔗 Advanced Analytics**
        - Sentiment-price correlation
        - Keyword extraction
        - Theme identification
        - Word frequency analysis
        """)
    
    st.markdown("---")
    st.markdown("## 🚀 How to Use")
    
    st.markdown("""
    1. **📍 Search** for a company or enter a ticker symbol in the sidebar
    2. **📅 Select** your analysis period (Day/Week/Month)
    3. **🔑 Add** your NewsData.io API key (optional - uses mock data otherwise)
    4. **▶️ Click** "Run Complete Analysis" to generate comprehensive report
    
    The tool will analyze:
    - Stock price movements and trading patterns
    - News headlines sentiment (positive/negative/neutral)
    - Correlation between news sentiment and price changes
    - Key themes and topics in news coverage
    """)
    
    st.markdown("## 💡 Try These Examples")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.code("AAPL")
        st.caption("Apple Inc.")
    with col2:
        st.code("TSLA")
        st.caption("Tesla")
    with col3:
        st.code("MSFT")
        st.caption("Microsoft")
    with col4:
        st.code("RELIANCE.BO")
        st.caption("Reliance Industries")
    
    st.info("👈 **Get started** by entering a stock symbol in the sidebar and clicking 'Run Complete Analysis'!")
    
    st.markdown("---")
    st.caption("📊 Built with Streamlit | 🤖 Powered by VADER Sentiment Analysis | 📈 Data from Yahoo Finance")