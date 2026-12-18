import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Screener Saham IDX", layout="centered")
st.title("📈 Screener Saham IDX")
st.caption("Tahap 1: data, chart, dan indikator dasar")


@st.cache_data(ttl=300)
def load_data(kode, periode):
    df = yf.download(
        f"{kode}.JK",
        period=periode,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def tambah_indikator(df):
    df = df.copy()
    for n in (20, 50, 200):
        df[f"SMA{n}"] = df["Close"].rolling(n).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI14"] = 100 - 100 / (1 + gain / loss)

    prev = df["Close"].shift()
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev).abs(),
            (df["Low"] - prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ATR%"] = df["ATR14"] / df["Close"] * 100
    df["VolAvg20"] = df["Volume"].rolling(20).mean()
    return df


def status_tren(last):
    c, s50, s200 = last["Close"], last["SMA50"], last["SMA200"]
    if pd.isna(s200):
        return "Data belum cukup untuk SMA200"
    if c > s50 > s200:
        return "🟢 Uptrend (harga > SMA50 > SMA200)"
    if c < s50 < s200:
        return "🔴 Downtrend (harga < SMA50 < SMA200)"
    return "🟡 Sideways / transisi"


kode = st.text_input("Kode saham (tanpa .JK)", "BBCA").upper().strip()
periode = st.selectbox("Periode data", ["6mo", "1y", "2y", "5y"], index=2)

if kode:
    df = load_data(kode, periode)
    if df.empty:
        st.error("Data tidak ditemukan. Cek kode saham atau coba lagi nanti.")
        st.stop()

    df = tambah_indikator(df)
    last, prev = df.iloc[-1], df.iloc[-2]
    chg = (last["Close"] / prev["Close"] - 1) * 100

    c1, c2 = st.columns(2)
    c1.metric("Harga", f"{last['Close']:,.0f}", f"{chg:+.2f}%")
    c2.metric("RSI (14)", f"{last['RSI14']:.1f}")
    c3, c4 = st.columns(2)
    c3.metric("ATR%", f"{last['ATR%']:.2f}%")
    vol_ratio = last["Volume"] / last["VolAvg20"] if last["VolAvg20"] else 0
    c4.metric("Volume vs rata-rata 20h", f"{vol_ratio:.2f}x")

    st.write(status_tren(last))

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Harga",
        ),
        row=1,
        col=1,
    )
    for n in (20, 50, 200):
        fig.add_trace(
            go.Scatter(x=df.index, y=df[f"SMA{n}"], name=f"SMA{n}", mode="lines"),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume"), row=2, col=1
    )
    fig.update_layout(
        height=550,
        xaxis_rangeslider_visible=False,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("10 hari terakhir")
    kolom = ["Close", "Volume", "RSI14", "ATR%"]
    st.dataframe(df[kolom].tail(10).round(2).sort_index(ascending=False))

st.caption(
    "Data Yahoo Finance, tertunda sekitar 15 menit. "
    "Alat bantu analisa, bukan saran keuangan."
)
