import glob
import re
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

st.set_page_config(page_title="Screener Saham IDX", layout="centered")
st.title("📈 Screener Saham IDX")

WIB = timezone(timedelta(hours=7))
UKURAN_BATCH = 100

# Cadangan kalau belum ada file daftar saham (hanya 30 saham likuid).
DAFTAR_CADANGAN = (
    "BBCA BBRI BMRI BBNI BRIS TLKM ISAT EXCL ASII UNTR "
    "UNVR ICBP INDF KLBF CPIN AMRT MAPI ACES ADRO PTBA "
    "ITMG ANTM MDKA MEDC PGAS SMGR INKP TOWR GOTO ARTO"
).split()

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


# ------------------------------------------------------------ INDIKATOR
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
        return bool(
            c > d["SMA50"] > d["SMA200"]
            and 40 <= d["RSI14"] <= 58
            and c <= d["SMA20"] * 1.03
        )
    if setup == "Swing: Breakout volume":
        return bool(c > d["SMA50"] and c > d["High20"] and vol_x >= 1.5)
    if setup == "Harian: Momentum":
        return bool(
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


# ---------------------------------------------------------- DAFTAR SAHAM
def baca_daftar(sumber):
    """Baca daftar kode saham dari file CSV atau Excel."""
    nama = str(getattr(sumber, "name", sumber)).lower()
    try:
        if nama.endswith(".xlsx"):
            tabel = pd.read_excel(sumber)
        else:
            tabel = pd.read_csv(sumber, sep=None, engine="python")
    except Exception:
        return []

    kolom = None
    for c in tabel.columns:
        if str(c).strip().lower() in (
            "kode", "code", "ticker", "kode saham", "stock code", "symbol"
        ):
            kolom = c
            break
    if kolom is None:
        kolom = tabel.columns[0]

    kode = (
        tabel[kolom]
        .astype(str)
        .str.upper()
        .str.strip()
        .str.replace(".JK", "", regex=False)
    )
    kode = [k for k in kode if re.fullmatch(r"[A-Z]{4}", k)]
    return list(dict.fromkeys(kode))


def ambil_daftar(upload):
    if upload is not None:
        return baca_daftar(upload), f"file upload: {upload.name}"
    berkas = sorted(glob.glob("*.xlsx") + glob.glob("*.csv"))
    for b in berkas:
        daftar = baca_daftar(b)
        if len(daftar) > 50:
            return daftar, f"file di repo: {b}"
    return DAFTAR_CADANGAN, "daftar cadangan (30 saham), belum ada file daftar saham"


# -------------------------------------------------------------- DATA
def ringkas(k, d):
    d = hitung_indikator(d)
    last = d.iloc[-1]
    if pd.isna(last["VolAvg20"]) or last["VolAvg20"] == 0:
        return None
    row = {
        "Kode": k,
        "Harga": float(last["Close"]),
        "Chg %": float(last["Chg%"]),
        "RSI": float(last["RSI14"]),
        "ATR %": float(last["ATR%"]),
        "Vol x": float(last["Volume"] / last["VolAvg20"]),
        "Nilai (M)": float(last["Close"] * last["VolAvg20"] / 1e9),
    }
    for s in SETUP:
        row[s] = cocok(d, s)
    return row


@st.cache_data(ttl=900, show_spinner=False)
def scan_batch(batch):
    rows, gagal = [], []
    tickers = [f"{k}.JK" for k in batch]
    try:
        raw = yf.download(
            tickers,
            period="1y",
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
    except Exception:
        return rows, list(batch)

    multi = isinstance(raw.columns, pd.MultiIndex)
    if not multi and len(batch) != 1:
        return rows, list(batch)

    for k in batch:
        try:
            d = (raw[f"{k}.JK"] if multi else raw).dropna()
            if len(d) < 60:
                gagal.append(k)
                continue
            r = ringkas(k, d)
            if r is None:
                gagal.append(k)
            else:
                rows.append(r)
        except Exception:
            gagal.append(k)
    return rows, gagal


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


# ---------------------------------------------------------------- UI
tab_screener, tab_chart = st.tabs(["🔍 Screener", "📈 Chart"])

with tab_screener:
    with st.expander("⚙️ Daftar saham yang dipindai"):
        upload = st.file_uploader(
            "Upload daftar saham (Excel .xlsx atau CSV) dari situs BEI",
            type=["xlsx", "csv"],
        )
        st.caption(
            "Atau taruh file Excel/CSV-nya langsung di repo GitHub, "
            "aplikasi akan memakainya otomatis."
        )
    daftar, sumber = ambil_daftar(upload)
    st.write(f"**{len(daftar)} saham** dari {sumber}")

    if st.button("🔄 Ambil data semua saham", use_container_width=True):
        batches = [
            tuple(daftar[i : i + UKURAN_BATCH])
            for i in range(0, len(daftar), UKURAN_BATCH)
        ]
        semua, semua_gagal = [], []
        bar = st.progress(0.0, text="Mulai mengambil data...")
        t0 = time.time()
        for i, b in enumerate(batches):
            rows, gagal = scan_batch(b)
            semua += rows
            semua_gagal += gagal
            bar.progress(
                (i + 1) / len(batches),
                text=f"Batch {i + 1}/{len(batches)} selesai",
            )
            time.sleep(1)
        bar.empty()
        st.session_state["scan"] = pd.DataFrame(semua)
        st.session_state["gagal"] = semua_gagal
        st.session_state["waktu"] = datetime.now(WIB).strftime("%d %b %Y %H:%M WIB")
        st.session_state["durasi"] = time.time() - t0

    if "scan" not in st.session_state or st.session_state["scan"].empty:
        st.info(
            "Ketuk tombol di atas untuk memindai semua saham. "
            "Pertama kali bisa makan waktu beberapa menit, "
            "jangan tutup atau kunci layar selama proses."
        )
    else:
        df = st.session_state["scan"]
        st.caption(
            f"Data diambil {st.session_state['waktu']} "
            f"({st.session_state['durasi']:.0f} detik). "
            f"{len(df)} saham berhasil, {len(st.session_state['gagal'])} gagal/kurang data."
        )

        setup = st.selectbox("Setup / gaya trading", list(SETUP.keys()))
        st.caption(SETUP[setup])
        c1, c2 = st.columns(2)
        min_nilai = c1.number_input(
            "Min. nilai transaksi (Rp miliar/hari)", min_value=0.0, value=10.0, step=5.0
        )
        min_harga = c2.number_input(
            "Min. harga (Rp)", min_value=0, value=100, step=50
        )

        mask = df[setup] & (df["Nilai (M)"] >= min_nilai) & (df["Harga"] >= min_harga)
        hasil = df[mask].sort_values("Vol x", ascending=False)

        st.success(f"{len(hasil)} kandidat dari {len(df)} saham.")
        if len(hasil):
            tampil = hasil[
                ["Kode", "Harga", "Chg %", "RSI", "ATR %", "Vol x", "Nilai (M)"]
            ].round(2)
            tampil["Harga"] = tampil["Harga"].round(0)
            st.dataframe(tampil, hide_index=True, use_container_width=True)
            st.caption(
                "Ini kandidat untuk dianalisa lebih lanjut, bukan sinyal beli. "
                "Cek chart dan news-nya dulu di tab Chart."
            )
        else:
            st.info("Belum ada yang memenuhi aturan. Itu normal, tidak setiap hari ada setup.")

        if st.session_state["gagal"]:
            with st.expander("Saham yang datanya gagal diambil"):
                st.write(", ".join(st.session_state["gagal"]))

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
