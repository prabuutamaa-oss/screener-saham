"""Mesin analisa RadarIDX.

Berisi indikator, zona entry confluence, sinyal kategori, probabilitas
historis, dan pembuatan trading plan. Tidak bergantung pada Streamlit,
jadi bisa diuji terpisah.
"""
import math

import numpy as np
import pandas as pd

H_HORIZON = 10      # hari bursa untuk menunggu target
UP_ATR = 2.0        # target: +2 x ATR
DN_ATR = 1.0        # stop: -1 x ATR
KATEGORI = ("Breakout", "Pullback", "Reversal", "Momentum")
REGIMES = ("Bullish", "Sideways", "Bearish")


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

def lantai(p):
    t = tick(p)
    return int(math.floor(p / t) * t)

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


# ================================================================ FITUR & SINYAL
def normalkan_index(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df


def siapkan(df):
    """Indikator lengkap + rasio volume."""
    d = hitung_indikator(normalkan_index(df))
    d["VolX"] = d["Volume"] / d["VolAvg20"].replace(0, np.nan)
    return d


def sinyal_kategori(d):
    """Sinyal setup per hari (boolean), aturan yang sama untuk hari ini dan riwayat."""
    c, o = d["Close"], d["Open"]
    volx = d["VolX"]
    tren = (c > d["SMA50"]) & (d["SMA50"] > d["SMA200"])
    s = pd.DataFrame(index=d.index)
    s["Breakout"] = (c > d["High20"]) & (volx >= 1.5) & (c > d["SMA50"])
    s["Pullback"] = tren & d["RSI14"].between(40, 58) & (c <= d["SMA20"] * 1.03)
    s["Reversal"] = (d["RSI14"].rolling(3).min() < 35) & (c > o) & (c > c.shift(1))
    s["Momentum"] = (
        (c > d["SMA20"])
        & (d["SMA20"] > d["SMA50"])
        & d["RSI14"].between(50, 70)
        & (volx >= 1.2)
        & (d["Chg%"] > 0)
    )
    return s.fillna(False).astype(bool)


def label_barrier(d, h=H_HORIZON, up=UP_ATR, dn=DN_ATR):
    """1 = harga menyentuh +up*ATR sebelum -dn*ATR dalam h hari; 0 = tidak; NaN = belum diketahui.
    Jika target dan stop tersentuh di hari yang sama, dianggap kena stop (konservatif)."""
    c = d["Close"].to_numpy(dtype=float)
    hi = d["High"].to_numpy(dtype=float)
    lo = d["Low"].to_numpy(dtype=float)
    atr = d["ATR14"].to_numpy(dtype=float)
    n = len(d)
    hasil = np.full(n, np.nan)
    up_lv, dn_lv = c + up * atr, c - dn * atr
    ter = np.zeros(n, dtype=bool)
    for k in range(1, h + 1):
        hk = np.full(n, np.nan)
        lk = np.full(n, np.nan)
        if n - k > 0:
            hk[: n - k] = hi[k:]
            lk[: n - k] = lo[k:]
        ada = ~np.isnan(hk)
        kena_up = ada & (hk >= up_lv) & ~ter
        kena_dn = ada & (lk <= dn_lv) & ~ter
        hasil[kena_dn] = 0.0
        hasil[kena_up & ~kena_dn] = 1.0
        ter |= kena_up | kena_dn
    cukup = (np.arange(n) + h) < n
    hasil[(~ter) & cukup] = 0.0
    hasil[np.isnan(atr)] = np.nan
    return hasil


def jarangkan(idx, gap=5):
    """Buang sinyal beruntun supaya sampel tidak dobel hitung."""
    keep, last = [], -10**9
    for i in idx:
        if i - last >= gap:
            keep.append(int(i))
            last = i
    return keep


# ============================================================ KONDISI IHSG
def regime_seri(ihsg):
    d = hitung_indikator(normalkan_index(ihsg))
    reg = pd.Series("Sideways", index=d.index, dtype=object)
    reg[(d["Close"] > d["SMA50"]) & (d["SMA50"] > d["SMA200"])] = "Bullish"
    reg[(d["Close"] < d["SMA50"]) & (d["SMA50"] < d["SMA200"])] = "Bearish"
    return reg


def status_ihsg(ihsg):
    """Kondisi IHSG terkini dan pengali risiko."""
    d = hitung_indikator(normalkan_index(ihsg))
    reg = regime_seri(ihsg).iloc[-1]
    mult = {"Bullish": 1.0, "Sideways": 0.75, "Bearish": 0.5}[reg]
    label = reg
    med = d["ATR%"].tail(120).median()
    if d["ATR%"].iloc[-1] > 1.5 * med:
        label += ", volatilitas tinggi"
        mult *= 0.75
    ret20 = float(d["Close"].iloc[-1] / d["Close"].iloc[-21] - 1) * 100 if len(d) > 21 else 0.0
    return {"regime": reg, "label": label, "mult": mult, "ret20": ret20}


# ======================================================= STATISTIK & PROBABILITAS
def statistik_saham(d, reg):
    """Hitung rekam jejak setup pada satu saham: {kat: (menang, n)} dan {(kat, regime): (menang, n)}."""
    sin = sinyal_kategori(d)
    lab = label_barrier(d)
    regv = reg.reindex(d.index, method="ffill").fillna("Sideways").to_numpy()
    per_kat, per_kr = {}, {}
    for kat in KATEGORI:
        idx = [
            i
            for i in np.flatnonzero(sin[kat].to_numpy())
            if i >= 60 and not np.isnan(lab[i])
        ]
        for i in jarangkan(idx):
            w = int(lab[i] == 1.0)
            a = per_kat.get(kat, (0, 0))
            per_kat[kat] = (a[0] + w, a[1] + 1)
            key = (kat, regv[i])
            b = per_kr.get(key, (0, 0))
            per_kr[key] = (b[0] + w, b[1] + 1)
    return {"per_kat": per_kat, "per_kat_reg": per_kr}


def gabung_pool(daftar):
    pk, pkr = {}, {}
    for s in daftar:
        for k, (w, n) in s["per_kat"].items():
            a = pk.get(k, (0, 0))
            pk[k] = (a[0] + w, a[1] + n)
        for k, (w, n) in s["per_kat_reg"].items():
            a = pkr.get(k, (0, 0))
            pkr[k] = (a[0] + w, a[1] + n)
    return {"per_kat": pk, "per_kat_reg": pkr}


P_ACAK = DN_ATR / (UP_ATR + DN_ATR)  # peluang impas jika harga acak (1/3)


def hitung_probabilitas(stat, pool, kat, reg, k_prior=10):
    """Peluang menyentuh target +2 ATR sebelum stop -1 ATR dalam 10 hari bursa.
    Prior = rata-rata seluruh pasar untuk setup & kondisi IHSG yang sama;
    lalu dikoreksi rekam jejak saham itu sendiri (shrinkage Bayesian)."""
    w_r, n_r = pool["per_kat_reg"].get((kat, reg), (0, 0))
    w_k, n_k = pool["per_kat"].get(kat, (0, 0))
    if n_r >= 30:
        p_prior, n_prior = w_r / n_r, n_r
    elif n_k >= 30:
        p_prior, n_prior = w_k / n_k, n_k
    else:
        p_prior, n_prior = P_ACAK, 0
    w, n = stat["per_kat"].get(kat, (0, 0))
    p = (w + k_prior * p_prior) / (n + k_prior)
    return {"p": float(p), "n": int(n), "menang": int(w), "p_pasar": float(p_prior), "n_pasar": int(n_prior)}


def keyakinan(n, n_pasar):
    if n_pasar == 0:
        return "Rendah (belum ada data pasar)"
    if n >= 8:
        return "Cukup"
    if n >= 3:
        return "Terbatas"
    return "Minim (mengandalkan rata-rata pasar)"


def sesuaikan(p, skor_sektor=0.0, skor_makro=0.0):
    """Koreksi heuristik dari berita (maks +/-4 poin sektor, +/-3 poin makro)."""
    adj_s = max(-0.04, min(0.04, 0.08 * skor_sektor))
    adj_m = max(-0.03, min(0.03, 0.06 * skor_makro))
    return float(max(0.02, min(0.95, p + adj_s + adj_m))), adj_s, adj_m


def edge_r(p):
    """Ekspektasi dalam satuan R untuk target 2:1 (sebelum fee)."""
    return p * UP_ATR / DN_ATR - (1 - p)


# ================================================================== TRADING PLAN
def target_dari_resistance(entry, stop, resistance, atr):
    rps = max(entry - stop, 1)
    atas = [r for r in resistance if r > entry]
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
        catatan = "Resistance terjauh pun memberi R:R di bawah 2."
    else:
        tp1 = bulatkan(entry + 2 * rps)
        tp2 = bulatkan(entry + 3 * rps)
        catatan = "Tidak ada resistance di atas, target proyeksi 2R/3R."
    rr1 = (tp1 - entry) / rps
    return {"tp1": tp1, "tp2": tp2, "rr1": rr1, "layak": rr1 >= 2, "catatan": catatan}


def rencana_dari_zona(z, resistance, atr, entry=None):
    if entry is None:
        entry = bulatkan((z["low"] + z["high"]) / 2)
    stop = lantai(z["low"] - 0.5 * atr)
    if stop >= entry:
        stop = lantai(entry - 0.5 * atr)
    t = target_dari_resistance(entry, stop, resistance, atr)
    return {"entry": entry, "stop": stop, **t}


def bangun_plan(d, kategori, az):
    """Plan untuk kategori setup. 'siap' = bisa dijalankan sekarang (R:R >= 2,
    entry terjangkau, stop tidak terlalu lebar)."""
    last = d.iloc[-1]
    harga, atr = float(last["Close"]), float(last["ATR14"])
    res = az["resistance"]
    entry, tipe, zona_txt = None, "Beli di harga pasar", ""
    stop = None
    if kategori in ("Pullback", "Reversal"):
        dekat = [z for z in az["zona"] if harga - z["high"] <= 1.0 * atr]
        if dekat:
            z = sorted(dekat, key=lambda x: (-x["skor"], x["jarak"]))[0]
            entry = bulatkan((z["low"] + z["high"]) / 2)
            stop = lantai(z["low"] - 0.5 * atr)
            tipe = "Limit di zona"
            zona_txt = f"{bulatkan(z['low'])}-{bulatkan(z['high'])}: {z['metode']}"
    if entry is None:
        entry = bulatkan(harga)
        if kategori == "Breakout":
            stop = lantai(min(float(last["High20"]), harga) - 1.0 * atr)
        elif kategori == "Momentum":
            stop = lantai(min(float(last["SMA20"]) - 0.25 * atr, entry - 1.0 * atr))
        elif kategori == "Reversal":
            stop = lantai(float(d["Low"].tail(3).min()) - 0.25 * atr)
        else:
            stop = lantai(entry - 2.0 * atr)
    if entry - stop > 2.5 * atr:
        stop = lantai(entry - 2.5 * atr)
    if stop >= entry:
        stop = lantai(entry - 1.0 * atr)
    if stop <= 0 or entry <= 0:
        return None
    t = target_dari_resistance(entry, stop, res, atr)
    rps = entry - stop
    terjangkau = (harga - entry) <= 1.0 * atr
    siap = bool(t["layak"] and terjangkau and rps / entry <= 0.10)
    return {
        "entry": int(entry),
        "stop": int(stop),
        "tp1": int(t["tp1"]),
        "tp2": int(t["tp2"]),
        "rr1": float(t["rr1"]),
        "layak": bool(t["layak"]),
        "siap": siap,
        "tipe_entry": tipe,
        "zona": zona_txt,
        "catatan": t["catatan"],
        "stop_pct": float(rps / entry * 100),
    }


def evaluasi_saham(kode, d, stat, pool, reg_now):
    """Daftar kandidat (satu per kategori yang aktif hari ini), terurut dari peluang tertinggi."""
    sin = sinyal_kategori(d).iloc[-1]
    hasil = []
    for kat in KATEGORI:
        if bool(sin[kat]):
            pr = hitung_probabilitas(stat, pool, kat, reg_now)
            pr["kategori"] = kat
            pr["keyakinan"] = keyakinan(pr["n"], pr["n_pasar"])
            hasil.append(pr)
    return sorted(hasil, key=lambda x: -x["p"])
