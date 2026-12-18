import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

st.set_page_config(page_title="Screener Saham IDX", layout="centered")
st.title("📈 Screener Saham IDX")

# Daftar awal saham likuid. Boleh diedit langsung di aplikasi.
DAFTAR_DEFAULT = (
    "BBCA BBRI BMRI BBNI BRIS TLKM ISAT EXCL ASII UNTR "
    "UNVR ICBP INDF KLBF CPIN AMRT MAPI ACES ADRO PTBA "
    "ITMG ANTM MDKA MEDC PGAS SMGR INKP TOWR GOTO ARTO"
)

SETUP = {
    "Swing: Pullback di uptrend": (
        "Harga > SMA50 > SMA200 (uptrend), RSI 40-58, dan harga dekat "
        "atau di bawah SMA20 (maks 3% di atasnya). Mencari saham uptrend "
        "yang sedang koreksi sehat."
    ),
    "Swing: Breakout volume": (
        "Harga > SMA50, harga menembus high tertinggi 20 hari "
        "sebelumnya, dan volume minimal 1.5x rata-rata 20 hari."
    ),
    "Harian: Momentum": (
        "Harga > SMA20 > SMA50, RSI 50-70, volume minimal 1.2x "
        "rata-rata 20 hari, dan hari ini naik."
    ),
}


def hitung_indikator(df):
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
    df["High20"] = df["High"].rolling(20).max().shift(1)
    df["Chg%"] = df["Close"].pct_change() * 100
    return df


@st.cache_data(ttl=300)
def load_satu(kode, periode):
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


@st.cache_data(ttl=600)
def load_banyak(daftar, periode="1y"):
    tickers = [f"{k}.JK" for k in daftar]
    raw = yf.download(
        tickers,
        period=periode,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    hasil = {}
    if not isinstance(raw.columns, pd.MultiIndex):
        d = raw.dropna()
        if len(d) >= 60:
            hasil[daftar[0]] = d
        return hasil
    for k in daftar:
        try:
            d = raw[f"{k}.JK"].dropna()
        except KeyError:
            continue
        if len(d) >= 60:
            hasil[k] = d
    return hasil


def cocok(df, setup):
    d = df.iloc[-1]
    if (
        pd.isna(d["SMA200"])
        or pd.isna(d["RSI14"])
        or pd.isna(d["VolAvg20"])
        or d["VolAvg20"] == 0
        or pd.isna(d["High20"])
    ):
        return False
    c = d["Close"]
    vol_x = d["Volume"] / d["VolAvg20"]
    if setup == "Swing: Pullback di uptrend":
        return (
            c > d["SMA50"] > d["SMA200"]
            and 40 <= d["RSI14"] <= 58
            and c <= d["SMA20"] * 1.03
        )
    if setup == "Swing: Breakout volume":
        return c > d["SMA50"] and c > d["High20"] and vol_x >= 1.5
    if setup == "Harian: Momentum":
        return (
            c > d["SMA20"] > d["SMA50"]
            and 50 <= d["RSI14"] <= 70
            and vol_x >= 1.2
            and d["Chg%"] > 0
        )
    return False


def status_tren(last):
    c, s50, s200 = last["Close"], last["SMA50"], last["SMA200"]
    if pd.isna(s200):
        return "Data belum cukup untuk SMA200"
    if c > s50 > s200:
        return "🟢 Uptrend (harga > SMA50 > SMA200)"
    if c < s50 < s200:
        return "🔴 Downtrend (harga < SMA50 < SMA200)"
    return "🟡 Sideways / transisi"


tab_screener, tab_chart = st.tabs(["🔍 Screener", "📈 Chart"])

# ---------------------------------------------------------------- SCREENER
with tab_screener:
    setup = st.selectbox("Setup / gaya trading", list(SETUP.keys()))
    st.caption(SETUP[setup])

    min_nilai = st.number_input(
        "Minimal nilai transaksi rata-rata harian (Rp miliar)",
        min_value=0.0,
        value=10.0,
        step=5.0,
        help="Filter likuiditas, supaya tidak dapat saham yang sepi.",
    )
    teks = st.text_area("Daftar saham yang dipantau (pisah spasi/koma)", DAFTAR_DEFAULT, height=120)

    if st.button("🚀 Jalankan screener", use_container_width=True):
        daftar = []
        for k in re.split(r"[\s,]+", teks.upper()):
            k = k.strip().replace(".JK", "")
            if k and k not in daftar:
                daftar.append(k)
        daftar = daftar[:60]

        if not daftar:
            st.warning("Daftar saham kosong.")
        else:
            with st.spinner(f"Mengambil data {len(daftar)} saham..."):
                data = load_banyak(tuple(daftar))

            baris = []
            for k, d in data.items():
                d = hitung_indikator(d)
                last = d.iloc[-1]
                nilai_m = last["Close"] * last["VolAvg20"] / 1e9
                if nilai_m < min_nilai:
                    continue
                if cocok(d, setup):
                    baris.append(
                        {
                            "Kode": k,
                            "Harga": round(last["Close"]),
                            "Chg %": round(last["Chg%"], 2),
                            "RSI": round(last["RSI14"], 1),
                            "ATR %": round(last["ATR%"], 2),
                            "Vol x": round(last["Volume"] / last["VolAvg20"], 2),
                            "Nilai (M)": round(nilai_m, 1),
                        }
                    )

            st.success(f"{len(baris)} kandidat dari {len(data)} saham yang datanya berhasil diambil.")
            if baris:
                hasil = pd.DataFrame(baris).sort_values("Vol x", ascending=False)
                st.dataframe(hasil, hide_index=True, use_container_width=True)
                st.caption(
                    "Ini kandidat untuk dianalisa lebih lanjut, bukan sinyal beli. "
                    "Cek chart dan news-nya dulu di tab Chart."
                )
            else:
                st.info("Belum ada yang memenuhi aturan hari ini. Itu normal, tidak setiap hari ada setup.")

            gagal = [k for k in daftar if k not in data]
            if gagal:
                st.caption("Data tidak tersedia / kurang untuk: " + ", ".join(gagal))

# ------------------------------------------------------------------- CHART
with tab_chart:
    kode = st.text_input("Kode saham (tanpa .JK)", "BBCA").upper().strip()
    periode = st.selectbox("Periode data", ["6mo", "1y", "2y", "5y"], index=2)

    if kode:
        df = load_satu(kode, periode)
        if df.empty:
            st.error("Data tidak ditemukan. Cek kode saham atau coba lagi nanti.")
        else:
            df = hitung_indikator(df)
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
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume"), row=2, col=1)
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
