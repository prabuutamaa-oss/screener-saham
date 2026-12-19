import glob
import math

import numpy as np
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
def tick(p):
    """Fraksi harga BEI."""
    if p < 200:
        return 1
    if p < 500:
        return 2
    if p < 2000:
        return 5
    if p < 5000:
        return 10
    return 25


def bulatkan(p):
    t = tick(p)
    return int(math.floor(p / t + 0.5) * t)


def rp(x):
    s = "-" if x < 0 else ""
    return s + "Rp" + f"{abs(x):,.0f}".replace(",", ".")


@st.cache_data(ttl=900)
def regime_ihsg():
    try:
        d = yf.download(
            "^JKSE", period="1y", interval="1d", auto_adjust=True, progress=False
        )
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d.dropna()
        if len(d) < 200:
            return None
        d = hitung_indikator(d)
        l = d.iloc[-1]
        c, s50, s200 = l["Close"], l["SMA50"], l["SMA200"]
        if c > s50 > s200:
            label, mult = "Bullish (harga > SMA50 > SMA200)", 1.0
        elif c < s50 < s200:
            label, mult = "Bearish (harga < SMA50 < SMA200)", 0.5
        else:
            label, mult = "Sideways / transisi", 0.75
        med = d["ATR%"].tail(120).median()
        if l["ATR%"] > 1.5 * med:
            label += ", volatilitas tinggi"
            mult *= 0.75
        return {"label": label, "mult": mult}
    except Exception:
        return None


def lantai(p):
    t = tick(p)
    return int(math.floor(p / t) * t)


# ------------------------------------------------ ZONA ENTRY (CONFLUENCE)
def cari_pivot(df, n=5):
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    ph, pl = [], []
    for i in range(n, len(df) - n):
        if h[i] >= h[i - n : i + n + 1].max():
            ph.append((i, float(h[i])))
        if l[i] <= l[i - n : i + n + 1].min():
            pl.append((i, float(l[i])))
    return ph, pl


def klaster_harga(titik, tol):
    titik = sorted(titik, key=lambda x: x[1])
    grup, cur = [], []
    for t in titik:
        if cur and t[1] - np.mean([c[1] for c in cur]) > tol:
            grup.append(cur)
            cur = []
        cur.append(t)
    if cur:
        grup.append(cur)
    return [
        {
            "harga": float(np.mean([c[1] for c in g])),
            "sentuh": len(g),
            "terakhir": max(c[0] for c in g),
        }
        for g in grup
    ]


def kumpulkan_kandidat(df, atr):
    """Kumpulkan level/zona dari tiap metode. Setiap kandidat: low, high, tipe, bobot."""
    n = len(df)
    o = df["Open"].to_numpy()
    h = df["High"].to_numpy()
    l = df["Low"].to_numpy()
    c = df["Close"].to_numpy()
    v = df["Volume"].to_numpy()
    harga = float(c[-1])
    tol = 0.5 * atr
    kand, catatan = [], {}

    def titik(p, tipe, bobot, lebar=0.25):
        kand.append(
            {"low": p - lebar * atr, "high": p + lebar * atr, "tipe": tipe, "bobot": bobot}
        )

    ph, pl = cari_pivot(df)

    # 1) Support/Resistance horizontal
    for k in klaster_harga(ph + pl, tol):
        if k["sentuh"] >= 2 and k["harga"] < harga:
            titik(k["harga"], "S/R", 1.5 if k["sentuh"] >= 3 else 1.0)

    # 2) RBS: resistance lama yang sudah ditembus (close) lalu jadi support
    for k in klaster_harga(ph, tol):
        lv = k["harga"]
        if lv < harga and k["terakhir"] < n - 1:
            setelah = c[k["terakhir"] + 1 :]
            if len(setelah) and setelah.max() > lv + 0.3 * atr:
                titik(lv, "RBS", 1.5)

    # 3) Fibonacci retracement dari impuls naik terakhir
    awal = max(0, n - 90)
    ih = awal + int(np.argmax(h[awal:]))
    if ih - awal >= 5:
        il = max(0, ih - 90) + int(np.argmin(l[max(0, ih - 90) : ih]))
        sh, sl = float(h[ih]), float(l[il])
        if sh - sl >= 3 * atr and harga > sl:
            catatan["fib"] = f"Swing low {sl:,.0f} → swing high {sh:,.0f}"
            for r, b in ((0.382, 0.75), (0.5, 1.5), (0.618, 1.5), (0.786, 0.75)):
                p = sh - r * (sh - sl)
                if p < harga:
                    nm = f"Fib {r * 100:.1f}%".replace(".0%", "%")
                    titik(p, "Fib", b, 0.2)
                    kand[-1]["ket"] = nm

    # 4) Order block bullish (candle turun terakhir sebelum dorongan naik kuat)
    ob = []
    for i in range(max(0, n - 120), n - 4):
        if c[i] < o[i] and c[i + 1 : i + 4].max() - h[i] >= 1.2 * atr:
            zl, zh = float(l[i]), float(h[i])
            if zh - zl > 2 * atr:
                zl, zh = float(min(o[i], c[i])), float(max(o[i], c[i]))
            if c[i + 1 :].min() >= zl and zl < harga:
                ob.append((zl, zh))
    for zl, zh in ob[-3:]:
        kand.append({"low": zl, "high": zh, "tipe": "Order block", "bobot": 1.5})

    # 5) Fair value gap bullish yang belum terisi penuh
    fvg = []
    for i in range(max(0, n - 120), n - 2):
        if l[i + 2] - h[i] >= 0.3 * atr:
            zl, zh = float(h[i]), float(l[i + 2])
            sisa = float(l[i + 3 :].min()) if i + 3 < n else np.inf
            if sisa > zl and zl < harga:
                fvg.append((zl, min(zh, sisa)))
    for zl, zh in fvg[-3:]:
        kand.append({"low": zl, "high": zh, "tipe": "FVG", "bobot": 1.0})

    # 6) Moving average
    for nm, b in (("SMA20", 0.5), ("SMA50", 1.0), ("SMA200", 1.0)):
        s = df[nm].iloc[-1]
        if not pd.isna(s) and s < harga:
            titik(float(s), nm, b, 0.2)

    # 7) Area volume besar (volume profile sederhana, 120 hari)
    w = slice(max(0, n - 120), n)
    tp = (h[w] + l[w] + c[w]) / 3
    if len(tp) > 30 and tp.max() > tp.min():
        hist, edge = np.histogram(tp, bins=24, weights=v[w])
        for j in range(len(hist)):
            if hist[j] >= 1.5 * hist.mean() and edge[j] < harga:
                kand.append(
                    {"low": float(edge[j]), "high": float(edge[j + 1]),
                     "tipe": "Area volume", "bobot": 1.0}
                )

    # target: resistance di atas harga (cluster pivot high + high periode)
    res = [k["harga"] for k in klaster_harga(ph, tol) if k["harga"] > harga * 1.005]
    res.append(float(h.max()))
    res = sorted(r for r in set(res) if r > harga * 1.005)
    merged = []
    for r in res:
        if merged and r - merged[-1] <= tol:
            continue
        merged.append(r)
    return kand, merged, catatan, harga


def analisa_zona(df, lookback=250, maks_jarak=15.0):
    df = df.tail(lookback).reset_index(drop=True)
    atr = float(df["ATR14"].iloc[-1])
    kand, resistance, catatan, harga = kumpulkan_kandidat(df, atr)

    for k in kand:
        k["high"] = min(k["high"], harga)
    kand = [k for k in kand if k["low"] < k["high"]]
    kand.sort(key=lambda x: x["low"])

    zonas, cur = [], None
    for k in kand:
        if (
            cur
            and k["low"] <= cur["high"] + 0.3 * atr
            and max(cur["high"], k["high"]) - min(cur["low"], k["low"]) <= 1.5 * atr
        ):
            cur["low"] = min(cur["low"], k["low"])
            cur["high"] = max(cur["high"], k["high"])
            cur["items"].append(k)
        else:
            if cur:
                zonas.append(cur)
            cur = {"low": k["low"], "high": k["high"], "items": [k]}
    if cur:
        zonas.append(cur)

    hasil = []
    for z in zonas:
        per_tipe = {}
        for it in z["items"]:
            nama = it.get("ket", it["tipe"])
            key = it["tipe"]
            if key not in per_tipe or it["bobot"] > per_tipe[key][0]:
                per_tipe[key] = (it["bobot"], nama)
        skor = sum(b for b, _ in per_tipe.values())
        metode = ", ".join(nm for _, nm in sorted(per_tipe.values(), key=lambda x: -x[0]))
        jarak = max((harga / z["high"] - 1) * 100, 0) if z["high"] > 0 else 99
        if len(per_tipe) >= 2 and jarak <= maks_jarak:
            kualitas = "Kuat" if skor >= 3.5 else ("Sedang" if skor >= 2.5 else "Lemah")
            hasil.append(
                {
                    "low": z["low"],
                    "high": z["high"],
                    "skor": skor,
                    "n_metode": len(per_tipe),
                    "metode": metode,
                    "jarak": jarak,
                    "kualitas": kualitas,
                }
            )
    hasil = sorted(hasil, key=lambda x: (-x["skor"], x["jarak"]))[:5]
    hasil = sorted(hasil, key=lambda x: -x["high"])
    return {"zona": hasil, "resistance": resistance, "fib": catatan.get("fib"), "atr": atr, "harga": harga}


def rencana_dari_zona(z, resistance, atr, entry=None):
    """Entry di tengah zona, stop di bawah zona, target di resistance berikutnya."""
    if entry is None:
        entry = bulatkan((z["low"] + z["high"]) / 2)
    stop = lantai(z["low"] - 0.5 * atr)
    if stop >= entry:
        stop = lantai(entry - 0.5 * atr)
    rps = max(entry - stop, 1)
    atas = [r for r in resistance if r > entry]
    catatan, layak = "", True
    cand = [(bulatkan(r - 0.1 * atr), r) for r in atas]
    cand = [(t, r) for t, r in cand if t > entry]
    bagus = [t for t, r in cand if (t - entry) / rps >= 2]
    if bagus:
        tp1 = bagus[0]
        lebih = [t for t in bagus if t > tp1]
        tp2 = lebih[0] if lebih else max(bulatkan(entry + 3 * rps), tp1)
        catatan = "Target di dekat resistance berikutnya."
    elif cand:
        tp1 = tp2 = cand[-1][0]
        layak = False
        catatan = "Resistance terjauh pun memberi R:R di bawah 2."
    else:
        tp1 = bulatkan(entry + 2 * rps)
        tp2 = bulatkan(entry + 3 * rps)
        catatan = "Tidak ada resistance di atas (dekat high periode), target proyeksi 2R/3R."
    return {
        "entry": entry,
        "stop": stop,
        "tp1": tp1,
        "tp2": tp2,
        "rr1": (tp1 - entry) / rps,
        "layak": layak and (tp1 - entry) / rps >= 2,
        "catatan": catatan,
    }


tab_screener, tab_plan, tab_chart = st.tabs(
    ["🔍 Screener", "🧮 Trading Plan", "📈 Chart"]
)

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

with tab_plan:
    st.subheader("Trading plan & ukuran posisi")
    kode_p = st.text_input("Kode saham (tanpa .JK)", "BBCA", key="kode_plan").upper().strip()
    gaya = st.selectbox("Gaya trading", ["Swing (stop 2x ATR)", "Harian (stop 1.5x ATR)"])
    k_atr = 2.0 if gaya.startswith("Swing") else 1.5

    c1, c2 = st.columns(2)
    modal = c1.number_input("Modal (Rp)", min_value=100000, value=10000000, step=1000000)
    risiko_pct = c2.number_input(
        "Risiko per trade (% modal)", min_value=0.1, max_value=5.0, value=1.0, step=0.1
    )
    c3, c4 = st.columns(2)
    maks_alok = c3.number_input(
        "Maks. alokasi per saham (% modal)", min_value=5, max_value=100, value=25, step=5
    )
    pakai_regime = c4.checkbox("Sesuaikan risiko dengan kondisi IHSG", value=True)
    with st.expander("Biaya transaksi (sesuaikan dengan brokermu)"):
        fee_beli = st.number_input("Fee beli (%)", min_value=0.0, max_value=1.0, value=0.15, step=0.01)
        fee_jual = st.number_input("Fee jual (%)", min_value=0.0, max_value=1.0, value=0.25, step=0.01)

    if kode_p:
        dp = load_satu(kode_p, "1y")
        if dp.empty or len(dp) < 60:
            st.error("Data tidak cukup untuk saham ini. Cek kode saham atau coba lagi nanti.")
        else:
            dp = hitung_indikator(dp)
            last = dp.iloc[-1]
            atr = float(last["ATR14"])
            harga = float(last["Close"])

            mult = 1.0
            reg = regime_ihsg()
            if reg:
                st.write(f"**Kondisi IHSG:** {reg['label']}")
                if pakai_regime:
                    mult = reg["mult"]
                    st.caption(f"Risiko per trade disesuaikan ×{mult:.2f} dari pengaturanmu.")
            else:
                st.caption("Kondisi IHSG tidak tersedia, risiko memakai pengaturan penuh.")
            risiko_efektif = risiko_pct * mult

            mode = st.radio(
                "Metode entry",
                ["Zona confluence", "Harga sekarang + ATR"],
                horizontal=True,
            )
            entry = stop = tp1 = tp2 = None
            ket_stop = f"Stop = entry - {k_atr}x ATR."

            if mode == "Zona confluence":
                az = analisa_zona(dp)
                zonas = az["zona"]
                if not zonas:
                    st.info(
                        "Tidak ada zona confluence (minimal 2 metode) dalam 15% di bawah harga. "
                        "Tunggu pullback, cek saham lain, atau coba mode 'Harga sekarang + ATR'."
                    )
                else:
                    st.write("**Zona entry di bawah harga sekarang**")
                    tabel_z = pd.DataFrame(
                        [
                            {
                                "Zona": f"{bulatkan(z['low']):,}-{bulatkan(z['high']):,}".replace(",", "."),
                                "Skor": round(z["skor"], 1),
                                "Kualitas": z["kualitas"],
                                "Jarak": f"{z['jarak']:.1f}%",
                                "Metode": z["metode"],
                            }
                            for z in zonas
                        ]
                    )
                    st.dataframe(tabel_z, hide_index=True, use_container_width=True)
                    if az["fib"]:
                        st.caption("Fibonacci dihitung dari: " + az["fib"])
                    pilih = st.selectbox(
                        "Pilih zona untuk dibuat plan",
                        list(range(len(zonas))),
                        format_func=lambda i: (
                            f"{bulatkan(zonas[i]['low'])}-{bulatkan(zonas[i]['high'])} "
                            f"(skor {zonas[i]['skor']:.1f}, {zonas[i]['kualitas']})"
                        ),
                    )
                    z = zonas[pilih]
                    rc0 = rencana_dari_zona(z, az["resistance"], atr)
                    entry = st.number_input(
                        "Harga entry (Rp), default tengah zona",
                        min_value=1,
                        value=int(rc0["entry"]),
                        step=int(tick(rc0["entry"])),
                        key=f"entry_z_{kode_p}_{pilih}",
                    )
                    rc = rencana_dari_zona(z, az["resistance"], atr, entry=entry)
                    stop, tp1, tp2 = rc["stop"], rc["tp1"], rc["tp2"]
                    ket_stop = (
                        "Stop = 0.5x ATR di bawah zona. " + rc["catatan"]
                    )
                    if rc["layak"] and z["n_metode"] >= 2:
                        st.success(
                            f"Setup memenuhi syarat: {z['n_metode']} metode bertemu, R:R ke TP1 = {rc['rr1']:.1f}."
                        )
                    else:
                        st.warning(
                            f"R:R ke TP1 hanya {rc['rr1']:.1f} (standar minimal 2). "
                            "Pertimbangkan menunggu entry lebih rendah atau lewati saham ini."
                        )
                    if not pd.isna(last["SMA200"]) and harga < float(last["SMA200"]):
                        st.warning("Harga di bawah SMA200, setup ini melawan tren utama.")
                    if az["resistance"]:
                        dekat = [r for r in az["resistance"] if r > entry][:3]
                        if dekat and stop < entry:
                            st.caption(
                                "Resistance di atas: "
                                + ", ".join(
                                    f"{rp(r)} ({(r - entry) / (entry - stop):.1f}R)" for r in dekat
                                )
                            )
            else:
                entry_def = bulatkan(harga)
                entry = st.number_input(
                    "Harga entry (Rp)",
                    min_value=1,
                    value=int(entry_def),
                    step=int(tick(entry_def)),
                    key=f"entry_{kode_p}",
                )
                stop = bulatkan(entry - k_atr * atr)

            if entry is None:
                pass
            elif stop <= 0 or stop >= entry:
                st.error("Stop loss tidak valid untuk harga ini. Coba ubah harga entry.")
            else:
                rps = entry - stop
                if tp1 is None:
                    tp1 = bulatkan(entry + 2 * rps)
                    tp2 = bulatkan(entry + 3 * rps)

                levels = pd.DataFrame(
                    [
                        {"Level": "Entry", "Harga": entry, "Jarak": "-", "R": "0"},
                        {"Level": "Stop loss", "Harga": stop, "Jarak": f"{(stop / entry - 1) * 100:.1f}%", "R": "-1R"},
                        {"Level": "TP1", "Harga": tp1, "Jarak": f"{(tp1 / entry - 1) * 100:+.1f}%", "R": f"+{(tp1 - entry) / rps:.1f}R"},
                        {"Level": "TP2", "Harga": tp2, "Jarak": f"{(tp2 / entry - 1) * 100:+.1f}%", "R": f"+{(tp2 - entry) / rps:.1f}R"},
                    ]
                )
                st.dataframe(levels, hide_index=True, use_container_width=True)
                st.caption(f"ATR14 = {atr:,.1f} ({atr / harga * 100:.1f}% dari harga). {ket_stop}")

                # --- ukuran posisi
                risiko_rp = modal * risiko_efektif / 100
                lot_risiko = int(risiko_rp // (rps * 100))
                lot_cap = int((modal * maks_alok / 100) // (entry * 100))
                lot = min(lot_risiko, lot_cap)

                if lot < 1:
                    st.warning(
                        "Dengan aturan risiko dan alokasi ini, 1 lot pun sudah melebihi batas. "
                        "Naikkan modal/persen risiko, atau cari saham dengan stop yang lebih sempit."
                    )
                else:
                    saham = lot * 100
                    nilai_beli = saham * entry
                    fee_b = nilai_beli * fee_beli / 100

                    def net_pl(harga_keluar):
                        nilai_jual = saham * harga_keluar
                        return nilai_jual - nilai_beli - fee_b - nilai_jual * fee_jual / 100

                    rugi_stop = net_pl(stop)
                    u1, u2 = net_pl(tp1), net_pl(tp2)

                    m1, m2 = st.columns(2)
                    m1.metric("Jumlah beli", f"{lot} lot")
                    m2.metric("Nilai beli", rp(nilai_beli), f"{nilai_beli / modal * 100:.1f}% modal", delta_color="off")
                    m3, m4 = st.columns(2)
                    m3.metric("Rugi jika kena stop", rp(rugi_stop), f"{abs(rugi_stop) / modal * 100:.2f}% modal", delta_color="off")
                    m4.metric("Laba bersih TP1 / TP2", f"{rp(u1)}", f"TP2: {rp(u2)}", delta_color="off")
                    st.caption(
                        f"Batas lot dari risiko: {lot_risiko}, dari alokasi maks: {lot_cap}. "
                        f"Rugi dan laba sudah memperhitungkan fee beli {fee_beli}% dan jual {fee_jual}%."
                    )

                    # --- peringatan
                    if lot == lot_cap and lot_cap < lot_risiko:
                        st.info("Ukuran posisi dibatasi oleh alokasi maksimal per saham, bukan oleh risiko.")
                    hi60 = float(dp["High"].tail(60).max())
                    if tp1 > hi60:
                        ruang = max((hi60 - entry) / rps, 0)
                        st.warning(
                            f"TP1 berada di atas high 60 hari ({rp(hi60)}), yang bisa jadi resistance. "
                            f"Ruang naik sampai situ sekitar {ruang:.1f}R, jadi R:R realistis lebih kecil dari 2."
                        )
                    if rps / entry > 0.08:
                        st.warning("Stop lebih dari 8% dari entry. Posisi jadi kecil dan setup kurang efisien.")
                    low10 = float(dp["Low"].tail(10).min())
                    if stop > low10:
                        st.caption(
                            f"Catatan: stop ada di atas low 10 hari terakhir ({rp(low10)}). "
                            "Stop di bawah level itu lebih 'aman' dari noise, tapi posisinya jadi lebih kecil."
                        )
                    nilai_harian = harga * float(last["VolAvg20"])
                    if nilai_harian > 0 and nilai_beli > 0.02 * nilai_harian:
                        st.warning("Nilai belimu lebih dari 2% transaksi harian saham ini. Risiko sulit keluar di harga yang diinginkan.")

    st.caption(
        "Ini alat bantu hitung, bukan saran keuangan. Aturan ARA/ARB belum dihitung. "
        "Ukuran posisi memakai risiko tetap; versi berbasis probabilitas menunggu hasil backtest (tahap 4)."
    )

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
