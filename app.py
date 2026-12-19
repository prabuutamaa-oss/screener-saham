import glob
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

import berita
import engine as E
import portofolio as PF

APP_NAME = "RadarIDX"
TAGLINE = "Peluang saham berbasis data"
WIB = timezone(timedelta(hours=7))
UKURAN_BATCH = 100
PERIODE = "3y"
JUMLAH_SEKTOR = 60  # berapa kandidat teratas yang dicari sektornya

DAFTAR_CADANGAN = (
    "BBCA BBRI BMRI BBNI BRIS TLKM ISAT EXCL ASII UNTR "
    "UNVR ICBP INDF KLBF CPIN AMRT MAPI ACES ADRO PTBA "
    "ITMG ANTM MDKA MEDC PGAS SMGR INKP TOWR GOTO ARTO"
).split()

try:
    from PIL import Image

    _ikon = Image.open("logo.png")
except Exception:
    _ikon = "📈"

st.set_page_config(
    page_title=f"{APP_NAME} | {TAGLINE}",
    page_icon=_ikon,
    layout="wide",
    initial_sidebar_state="collapsed",
)

LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="46" height="46">'
    '<rect width="512" height="512" rx="112" fill="#0B1220"/>'
    '<g fill="none" stroke="#2DD4BF" stroke-width="5">'
    '<circle cx="256" cy="256" r="190" opacity=".27"/><circle cx="256" cy="256" r="130" opacity=".35"/>'
    '<circle cx="256" cy="256" r="70" opacity=".43"/></g>'
    '<g stroke="#22C55E" stroke-width="9"><line x1="150" y1="250" x2="150" y2="400"/>'
    '<line x1="256" y1="180" x2="256" y2="350"/></g>'
    '<line x1="362" y1="100" x2="362" y2="290" stroke="#2DD4BF" stroke-width="9"/>'
    '<rect x="120" y="300" width="60" height="80" rx="8" fill="#22C55E"/>'
    '<rect x="226" y="230" width="60" height="100" rx="8" fill="#22C55E"/>'
    '<rect x="332" y="150" width="60" height="120" rx="8" fill="#2DD4BF"/></svg>'
)

st.markdown(
    """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stToolbar"] {display: none;}
[data-testid="stDecoration"] {display: none;}
.block-container {padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1250px;}
.rx-header {display:flex; align-items:center; gap:14px; padding: 4px 0 14px 0;
  border-bottom: 1px solid rgba(128,128,128,.25); margin-bottom: 14px;}
.rx-title {font-size: 1.65rem; font-weight: 800; letter-spacing: .3px; line-height: 1.1;}
.rx-title span {color: #2DD4BF;}
.rx-sub {font-size: .85rem; opacity: .7;}
div[data-testid="stMetric"] {background: rgba(45,212,191,.07);
  border: 1px solid rgba(45,212,191,.25); padding: 10px 14px; border-radius: 12px;}
div[data-testid="stMetricValue"] {font-size: 1.35rem;}
.stTabs [data-baseweb="tab"] {font-weight: 600;}
.stButton > button {border-radius: 10px; font-weight: 700;}
.rx-card {border: 1px solid rgba(128,128,128,.25); border-radius: 14px;
  padding: 12px 16px; margin: 8px 0; background: rgba(128,128,128,.06);}
.rx-note {font-size: .82rem; opacity: .75;}
</style>
""",
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="rx-header">{LOGO_SVG}<div><div class="rx-title">Radar<span>IDX</span></div>'
    f'<div class="rx-sub">{TAGLINE}</div></div></div>',
    unsafe_allow_html=True,
)


# ============================================================== DATA
def _bersihkan(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


@st.cache_data(ttl=3600, show_spinner=False)
def get_ihsg():
    return _bersihkan(
        yf.download("^JKSE", period=PERIODE, interval="1d", auto_adjust=True, progress=False)
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_satu(kode):
    return _bersihkan(
        yf.download(f"{kode}.JK", period=PERIODE, interval="1d", auto_adjust=True, progress=False)
    )


@st.cache_data(ttl=900, show_spinner=False)
def scan_batch(batch):
    """Unduh satu batch saham, hitung indikator, rekam jejak setup, dan setup aktif hari ini."""
    reg = E.regime_seri(get_ihsg())
    items, gagal = [], []
    try:
        raw = yf.download(
            [f"{k}.JK" for k in batch],
            period=PERIODE,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
    except Exception:
        return items, list(batch)
    multi = isinstance(raw.columns, pd.MultiIndex)
    if not multi and len(batch) != 1:
        return items, list(batch)
    for k in batch:
        try:
            d = (raw[f"{k}.JK"] if multi else raw).dropna()
            if len(d) < 260:
                gagal.append(k)
                continue
            d = E.siapkan(d)
            last = d.iloc[-1]
            if pd.isna(last["VolAvg20"]) or last["VolAvg20"] == 0:
                gagal.append(k)
                continue
            sin = E.sinyal_kategori(d).iloc[-1]
            aktif = [kat for kat in E.KATEGORI if bool(sin[kat])]
            items.append(
                {
                    "kode": k,
                    "harga": float(last["Close"]),
                    "chg": float(last["Chg%"]),
                    "nilai_m": float(last["Close"] * last["VolAvg20"] / 1e9),
                    "stat": E.statistik_saham(d, reg),
                    "aktif": aktif,
                    "d": d.tail(260) if aktif else None,
                }
            )
        except Exception:
            gagal.append(k)
    return items, gagal


def _sektor_satu(kode):
    try:
        return yf.Ticker(f"{kode}.JK").info.get("sector") or ""
    except Exception:
        return ""


@st.cache_data(ttl=604800, show_spinner=False)
def ambil_sektor(kodes):
    with ThreadPoolExecutor(max_workers=8) as ex:
        hasil = list(ex.map(_sektor_satu, kodes))
    return dict(zip(kodes, hasil))


@st.cache_data(ttl=1800, show_spinner=False)
def ambil_berita():
    return berita.ambil_semua()


# ======================================================== DAFTAR SAHAM
def baca_daftar(sumber):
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
        if str(c).strip().lower() in ("kode", "code", "ticker", "kode saham", "stock code", "symbol"):
            kolom = c
            break
    if kolom is None:
        kolom = tabel.columns[0]
    kode = (
        tabel[kolom].astype(str).str.upper().str.strip().str.replace(".JK", "", regex=False)
    )
    kode = [k for k in kode if re.fullmatch(r"[A-Z]{4}", k)]
    return list(dict.fromkeys(kode))


def ambil_daftar(upload):
    if upload is not None:
        return baca_daftar(upload), f"file upload: {upload.name}"
    for b in sorted(glob.glob("*.xlsx") + glob.glob("*.csv")):
        daftar = baca_daftar(b)
        if len(daftar) > 50:
            return daftar, f"file di repo: {b}"
    return DAFTAR_CADANGAN, "daftar cadangan (30 saham), belum ada file daftar saham"


# ============================================================= PEMINDAIAN
def jalankan_scan(daftar):
    t0 = time.time()
    ihsg = get_ihsg()
    status = E.status_ihsg(ihsg)

    batches = [tuple(daftar[i : i + UKURAN_BATCH]) for i in range(0, len(daftar), UKURAN_BATCH)]
    items, gagal = [], []
    bar = st.progress(0.0, text="Mengunduh data pasar...")
    for i, b in enumerate(batches):
        it, g = scan_batch(b)
        items += it
        gagal += g
        bar.progress((i + 1) / len(batches), text=f"Mengunduh data: batch {i + 1}/{len(batches)}")
        time.sleep(1)

    bar.progress(1.0, text="Menghitung peluang dan trading plan...")
    pool = E.gabung_pool([x["stat"] for x in items])
    reg_now = status["regime"]

    kandidat = []
    for it in items:
        if not it["aktif"]:
            continue
        opsi = []
        for kat in it["aktif"]:
            pr = E.hitung_probabilitas(it["stat"], pool, kat, reg_now)
            pr["kategori"] = kat
            pr["keyakinan"] = E.keyakinan(pr["n"], pr["n_pasar"])
            opsi.append(pr)
        pr = sorted(opsi, key=lambda x: -x["p"])[0]
        try:
            az = E.analisa_zona(it["d"])
            plan = E.bangun_plan(it["d"], pr["kategori"], az)
        except Exception:
            plan = None
        if plan is None:
            continue
        kandidat.append({"it": it, "pr": pr, "plan": plan, "az": az})

    # sektor dan berita hanya untuk kandidat teratas yang likuid
    kandidat.sort(key=lambda x: -x["pr"]["p"])
    layak_cari = [k for k in kandidat if k["it"]["nilai_m"] >= 5][:JUMLAH_SEKTOR]
    sektor = ambil_sektor(tuple(k["it"]["kode"] for k in layak_cari)) if layak_cari else {}
    news = ambil_berita()
    skor_makro = news["makro"][0]

    baris, detail = [], {}
    for k in kandidat:
        it, pr, plan = k["it"], k["pr"], k["plan"]
        kode = it["kode"]
        kunci = sektor.get(kode, "")
        skor_s = news["sektor"].get(kunci, (0.0, 0))[0] if kunci else 0.0
        p_adj, adj_s, adj_m = E.sesuaikan(pr["p"], skor_s, skor_makro)
        baris.append(
            {
                "Kode": kode,
                "Sektor": berita.nama_sektor(kunci) if kunci else "-",
                "Kategori": pr["kategori"],
                "Peluang": p_adj * 100,
                "Edge (R)": E.edge_r(p_adj),
                "Data": pr["n"],
                "Entry": plan["entry"],
                "Stop": plan["stop"],
                "TP1": plan["tp1"],
                "TP2": plan["tp2"],
                "R:R": plan["rr1"],
                "Jenis entry": plan["tipe_entry"],
                "Siap": plan["siap"],
                "Nilai (M)": it["nilai_m"],
                "Harga": it["harga"],
            }
        )
        detail[kode] = {
            "pr": pr,
            "plan": plan,
            "az": k["az"],
            "d": it["d"],
            "p_adj": p_adj,
            "adj_s": adj_s,
            "adj_m": adj_m,
            "skor_s": skor_s,
            "sektor_kunci": kunci,
        }

    hasil = pd.DataFrame(baris)
    if not hasil.empty:
        hasil = hasil.sort_values("Peluang", ascending=False).reset_index(drop=True)
    st.session_state["hasil"] = hasil
    st.session_state["detail"] = detail
    st.session_state["pool"] = pool
    st.session_state["status"] = status
    st.session_state["berita"] = news
    st.session_state["meta"] = {
        "waktu": datetime.now(WIB).strftime("%d %b %Y %H:%M WIB"),
        "durasi": time.time() - t0,
        "dipindai": len(items),
        "gagal": gagal,
        "setup_aktif": len(kandidat),
    }
    bar.empty()


# ================================================================ GRAFIK
def gambar_chart(d, plan=None, jumlah=130):
    x = d.tail(jumlah)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
    fig.add_trace(
        go.Candlestick(
            x=x.index, open=x["Open"], high=x["High"], low=x["Low"], close=x["Close"],
            name="Harga", increasing_line_color="#22C55E", decreasing_line_color="#EF4444",
        ),
        row=1, col=1,
    )
    for n, warna in ((20, "#FBBF24"), (50, "#60A5FA"), (200, "#A78BFA")):
        if f"SMA{n}" in x:
            fig.add_trace(
                go.Scatter(x=x.index, y=x[f"SMA{n}"], name=f"SMA{n}", mode="lines",
                           line=dict(width=1.2, color=warna)),
                row=1, col=1,
            )
    fig.add_trace(go.Bar(x=x.index, y=x["Volume"], name="Volume", marker_color="rgba(148,163,184,.5)"), row=2, col=1)
    if plan:
        for nama, nilai, warna in (
            ("Entry", plan["entry"], "#2DD4BF"),
            ("Stop", plan["stop"], "#EF4444"),
            ("TP1", plan["tp1"], "#22C55E"),
            ("TP2", plan["tp2"], "#16A34A"),
        ):
            fig.add_hline(
                y=nilai, line_dash="dash", line_color=warna, line_width=1.3,
                annotation_text=f"{nama} {nilai:,}".replace(",", "."), annotation_position="right",
                row=1, col=1,
            )
    fig.update_layout(
        template="plotly_dark", height=520, xaxis_rangeslider_visible=False,
        margin=dict(l=0, r=60, t=10, b=0), legend=dict(orientation="h"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def tabel_level(plan):
    e = plan["entry"]
    rps = max(e - plan["stop"], 1)
    return pd.DataFrame(
        [
            {"Level": "Entry", "Harga": e, "Jarak": "-", "R": "0"},
            {"Level": "Stop loss", "Harga": plan["stop"], "Jarak": f"{(plan['stop'] / e - 1) * 100:.1f}%", "R": "-1R"},
            {"Level": "TP1", "Harga": plan["tp1"], "Jarak": f"{(plan['tp1'] / e - 1) * 100:+.1f}%", "R": f"+{(plan['tp1'] - e) / rps:.1f}R"},
            {"Level": "TP2", "Harga": plan["tp2"], "Jarak": f"{(plan['tp2'] / e - 1) * 100:+.1f}%", "R": f"+{(plan['tp2'] - e) / rps:.1f}R"},
        ]
    )


def panel_detail(kode, info, reg_now):
    pr, plan, az = info["pr"], info["plan"], info["az"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peluang naik", f"{info['p_adj'] * 100:.0f}%")
    c2.metric("Edge", f"{E.edge_r(info['p_adj']):+.2f} R")
    c3.metric("Kategori", pr["kategori"])
    c4.metric("Sektor", berita.nama_sektor(info["sektor_kunci"]) if info["sektor_kunci"] else "-")

    st.markdown("**Dari mana angka peluang ini**")
    st.markdown(
        f"- Rata-rata seluruh pasar untuk setup **{pr['kategori']}** saat IHSG **{reg_now}**: "
        f"**{pr['p_pasar'] * 100:.0f}%** (dari {pr['n_pasar']:,} kejadian historis).\n"
        f"- Rekam jejak **{kode}** sendiri: **{pr['menang']} dari {pr['n']}** kejadian berhasil. "
        f"Hasil ini dicampur dengan rata-rata pasar, makin sedikit datanya makin condong ke rata-rata pasar.\n"
        f"- Koreksi berita (heuristik): sektor **{info['adj_s'] * 100:+.1f}** poin, makro **{info['adj_m'] * 100:+.1f}** poin.\n"
        f"- Keyakinan data: **{pr['keyakinan']}**."
    )

    cl, cr = st.columns([1, 1])
    with cl:
        st.markdown("**Trading plan**")
        st.dataframe(tabel_level(plan), hide_index=True, use_container_width=True)
        st.caption(
            f"{plan['tipe_entry']}"
            + (f" ({plan['zona']})" if plan["zona"] else "")
            + f". Stop {plan['stop_pct']:.1f}% dari entry. {plan['catatan']}"
        )
        if plan["siap"]:
            st.success("Bisa dijalankan sekarang: R:R memenuhi syarat dan entry terjangkau.")
        else:
            st.warning("Belum memenuhi syarat dijalankan sekarang (R:R < 2, entry jauh, atau stop terlalu lebar).")
    with cr:
        if az["zona"]:
            st.markdown("**Zona confluence di bawah harga**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Zona": f"{E.bulatkan(z['low'])}-{E.bulatkan(z['high'])}",
                            "Skor": round(z["skor"], 1),
                            "Metode": z["metode"],
                        }
                        for z in az["zona"]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("Tidak ada zona confluence berkualitas di dekat harga.")
    st.plotly_chart(gambar_chart(info["d"], plan), use_container_width=True)


# ==================================================================== TAB
tab_peluang, tab_portofolio, tab_analisa, tab_tentang = st.tabs(
    ["🎯 Peluang", "🧺 Portofolio", "📈 Analisa Saham", "ℹ️ Tentang"]
)

# ---------------------------------------------------------------- PELUANG
with tab_peluang:
    with st.expander("⚙️ Daftar saham yang dipindai"):
        upload = st.file_uploader("Upload daftar saham (Excel .xlsx atau CSV) dari situs BEI", type=["xlsx", "csv"])
        st.caption("Atau taruh file Excel/CSV-nya di repo GitHub, aplikasi akan memakainya otomatis.")
    daftar, sumber = ambil_daftar(upload)
    st.caption(f"{len(daftar)} saham dari {sumber}")

    if st.button("🔄 Pindai pasar sekarang", use_container_width=True, type="primary"):
        jalankan_scan(daftar)

    if "hasil" not in st.session_state:
        st.info(
            "Ketuk **Pindai pasar sekarang**. Pertama kali bisa beberapa menit karena data 3 tahun "
            "semua saham diunduh. Jangan kunci layar selama proses."
        )
    else:
        hasil, meta, status = st.session_state["hasil"], st.session_state["meta"], st.session_state["status"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Kondisi IHSG", status["regime"], f"{status['ret20']:+.1f}% / 20 hari", delta_color="off")
        m2.metric("Saham dipindai", f"{meta['dipindai']:,}")
        m3.metric("Setup aktif", f"{meta['setup_aktif']:,}")
        m4.metric("Siap dijalankan", f"{int(hasil['Siap'].sum()) if not hasil.empty else 0}")
        st.caption(f"Data diambil {meta['waktu']} ({meta['durasi']:.0f} detik). {len(meta['gagal'])} saham gagal/kurang data. Risiko disesuaikan IHSG: ×{status['mult']:.2f}.")

        f1, f2, f3 = st.columns(3)
        hanya_siap = f1.toggle("Hanya yang siap dijalankan", value=True)
        min_nilai = f2.number_input("Min. nilai transaksi (Rp miliar/hari)", min_value=0.0, value=10.0, step=5.0)
        min_harga = f3.number_input("Min. harga (Rp)", min_value=0, value=100, step=50)
        f4, f5 = st.columns(2)
        kat_pilih = f4.multiselect("Kategori", list(E.KATEGORI), default=list(E.KATEGORI))
        top_n = f5.slider("Jumlah ditampilkan", 5, 60, 25)

        if hasil.empty:
            st.info("Belum ada setup aktif di data ini.")
        else:
            m = hasil["Kategori"].isin(kat_pilih) & (hasil["Nilai (M)"] >= min_nilai) & (hasil["Harga"] >= min_harga)
            if hanya_siap:
                m &= hasil["Siap"]
            tampil = hasil[m].head(top_n).reset_index(drop=True)
            if tampil.empty:
                st.info("Tidak ada saham yang lolos filter. Itu wajar, tidak setiap hari ada setup yang layak.")
            else:
                if tampil["Peluang"].max() <= 100 / 3:
                    st.warning(
                        "Semua setup hari ini ada di bawah titik impas (33%). Artinya secara historis "
                        "belum ada keunggulan statistik, sebaiknya tidak memaksa masuk."
                    )
                tampil.insert(0, "#", range(1, len(tampil) + 1))
                st.dataframe(
                    tampil[["#", "Kode", "Peluang", "Kategori", "Sektor", "Entry", "Stop", "TP1", "TP2", "R:R", "Jenis entry", "Edge (R)", "Data"]],
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Peluang": st.column_config.ProgressColumn("Peluang naik", min_value=0, max_value=100, format="%.0f%%"),
                        "R:R": st.column_config.NumberColumn("R:R", format="%.1f"),
                        "Edge (R)": st.column_config.NumberColumn("Edge (R)", format="%+.2f"),
                        "Entry": st.column_config.NumberColumn("Entry", format="%d"),
                        "Stop": st.column_config.NumberColumn("Stop", format="%d"),
                        "TP1": st.column_config.NumberColumn("TP1", format="%d"),
                        "TP2": st.column_config.NumberColumn("TP2", format="%d"),
                        "Data": st.column_config.NumberColumn("Sampel", help="Jumlah kejadian historis setup ini pada saham tersebut"),
                    },
                )
                st.markdown(
                    '<div class="rx-note">Peluang naik = kemungkinan harga menyentuh +2×ATR sebelum -1×ATR dalam '
                    "10 hari bursa, dihitung dari kejadian serupa di masa lalu. Bukan jaminan. "
                    "Bukan saran keuangan.</div>",
                    unsafe_allow_html=True,
                )
                st.markdown("---")
                pilih = st.selectbox("Lihat detail saham", tampil["Kode"].tolist())
                panel_detail(pilih, st.session_state["detail"][pilih], status["regime"])

# -------------------------------------------------------------- PORTOFOLIO
with tab_portofolio:
    st.subheader("Alokasi portofolio dan manajemen risiko")
    if "hasil" not in st.session_state or st.session_state["hasil"].empty:
        st.info("Jalankan pemindaian di tab Peluang dulu. Saham dari hasil screener akan muncul di sini.")
    else:
        hasil = st.session_state["hasil"]
        status = st.session_state["status"]
        calon = hasil[hasil["Siap"]]
        if calon.empty:
            st.info("Belum ada saham yang siap dijalankan dari hasil pemindaian terakhir.")
        else:
            default = calon["Kode"].head(5).tolist()
            pilihan = st.multiselect("Saham yang dimasukkan ke portofolio", calon["Kode"].tolist(), default=default)
            p1, p2 = st.columns(2)
            modal = p1.number_input("Modal (Rp)", min_value=1000000, value=10000000, step=1000000)
            profil = p2.selectbox("Profil risiko", list(PF.PROFIL.keys()), index=1)
            p3, p4 = st.columns(2)
            maks_saham = p3.slider("Maks. alokasi per saham (% modal)", 5, 50, 25, 5)
            maks_sektor = p4.slider("Maks. alokasi per sektor (% modal)", 10, 80, 40, 5)
            with st.expander("Biaya transaksi (sesuaikan dengan brokermu)"):
                fee_beli = st.number_input("Fee beli (%)", min_value=0.0, max_value=1.0, value=0.15, step=0.01)
                fee_jual = st.number_input("Fee jual (%)", min_value=0.0, max_value=1.0, value=0.25, step=0.01)

            kand = []
            for _, r in calon[calon["Kode"].isin(pilihan)].iterrows():
                kand.append(
                    {
                        "kode": r["Kode"],
                        "sektor": r["Sektor"] if r["Sektor"] != "-" else None,
                        "p": r["Peluang"] / 100,
                        "entry": int(r["Entry"]),
                        "stop": int(r["Stop"]),
                        "tp1": int(r["TP1"]),
                    }
                )
            if not kand:
                st.info("Pilih minimal satu saham.")
            else:
                df, ring, ditolak = PF.alokasi(
                    kand, modal, profil, status["regime"], status["mult"],
                    maks_per_saham=maks_saham, maks_per_sektor=maks_sektor,
                    fee_beli=fee_beli, fee_jual=fee_jual,
                )
                a1, a2, a3, a4 = st.columns(4)
                a1.metric("Eksposur", f"{ring['eksposur']:.0f}%", f"maks {ring['eksposur_maks']:.0f}% (IHSG {status['regime']})", delta_color="off")
                a2.metric("Kas tersisa", f"Rp{ring['kas']:,.0f}".replace(",", "."))
                a3.metric("Rugi jika semua stop kena", f"{ring['risiko_pct']:.2f}%", f"batas {ring['heat_maks']:.0f}%", delta_color="off")
                a4.metric("Jumlah posisi", f"{len(df)}")

                if not df.empty:
                    tabel = pd.DataFrame(
                        {
                            "Kode": df["kode"],
                            "Sektor": df["sektor"],
                            "Peluang": df["p"] * 100,
                            "Lot": df["lot"],
                            "Nilai (Rp)": df["nilai"].round(0),
                            "Bobot %": df["bobot"].round(1),
                            "Entry": df["entry"],
                            "Stop": df["stop"],
                            "TP1": df["tp1"],
                            "Rugi jika stop (Rp)": df["rugi_stop"].round(0),
                            "Rugi % modal": df["risiko_pct"].round(2),
                        }
                    )
                    st.dataframe(
                        tabel, hide_index=True, use_container_width=True,
                        column_config={"Peluang": st.column_config.NumberColumn("Peluang", format="%.0f%%")},
                    )
                    fig = go.Figure(
                        go.Bar(x=list(ring["per_sektor"].keys()), y=list(ring["per_sektor"].values()), marker_color="#2DD4BF")
                    )
                    fig.update_layout(
                        template="plotly_dark", height=260, title="Alokasi per sektor (% modal)",
                        margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.download_button(
                        "⬇️ Unduh alokasi (CSV)", tabel.to_csv(index=False).encode("utf-8"),
                        file_name="alokasi_portofolio.csv", mime="text/csv",
                    )
                if ditolak:
                    with st.expander(f"Tidak dialokasikan ({len(ditolak)})"):
                        for k, alasan in ditolak:
                            st.write(f"**{k}**: {alasan}")
                st.markdown(
                    '<div class="rx-note">Ukuran tiap posisi memakai fractional Kelly dari peluang saham, '
                    "dibatasi profil risiko, batas per saham dan sektor, eksposur total sesuai kondisi IHSG, "
                    "dan batas total risiko. Saham tanpa edge statistik otomatis tidak dialokasikan.</div>",
                    unsafe_allow_html=True,
                )

# ------------------------------------------------------------------ ANALISA
with tab_analisa:
    kode = st.text_input("Kode saham (tanpa .JK)", "BBCA").upper().strip()
    if kode:
        df = load_satu(kode)
        if df.empty or len(df) < 260:
            st.error("Data tidak cukup untuk saham ini. Cek kode saham atau coba lagi nanti.")
        else:
            d = E.siapkan(df)
            last, prev = d.iloc[-1], d.iloc[-2]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Harga", f"{last['Close']:,.0f}".replace(",", "."), f"{(last['Close'] / prev['Close'] - 1) * 100:+.2f}%")
            c2.metric("RSI (14)", f"{last['RSI14']:.1f}")
            c3.metric("ATR%", f"{last['ATR%']:.2f}%")
            c4.metric("Volume vs rata-rata", f"{last['VolX']:.2f}x")

            ihsg = get_ihsg()
            status = st.session_state.get("status") or E.status_ihsg(ihsg)
            pool = st.session_state.get("pool") or {"per_kat": {}, "per_kat_reg": {}}
            stat = E.statistik_saham(d, E.regime_seri(ihsg))
            cands = E.evaluasi_saham(kode, d, stat, pool, status["regime"])
            az = E.analisa_zona(d)

            if not cands:
                st.info("Saat ini tidak ada setup aktif (Breakout, Pullback, Reversal, Momentum) pada saham ini.")
                st.plotly_chart(gambar_chart(d), use_container_width=True)
            else:
                if not pool["per_kat"]:
                    st.caption("Catatan: pemindaian pasar belum dijalankan, jadi peluang belum memakai rata-rata seluruh pasar.")
                pilih_kat = st.radio("Setup aktif", [c["kategori"] for c in cands], horizontal=True)
                pr = [c for c in cands if c["kategori"] == pilih_kat][0]
                plan = E.bangun_plan(d, pilih_kat, az)
                if plan is None:
                    st.warning("Plan tidak bisa dibuat untuk saham ini.")
                else:
                    p_adj, adj_s, adj_m = E.sesuaikan(pr["p"])
                    info = {
                        "pr": pr, "plan": plan, "az": az, "d": d, "p_adj": p_adj,
                        "adj_s": adj_s, "adj_m": adj_m, "skor_s": 0.0, "sektor_kunci": "",
                    }
                    panel_detail(kode, info, status["regime"])

# ------------------------------------------------------------------- TENTANG
with tab_tentang:
    st.markdown(
        f"""
### Tentang {APP_NAME}

**Cara kerja peluang.** Untuk setiap saham, aplikasi mencari kejadian serupa di 3 tahun terakhir
(setup yang sama, kondisi IHSG yang sama) dan menghitung seberapa sering harga menyentuh target
**+2×ATR sebelum stop -1×ATR dalam 10 hari bursa**. Rata-rata seluruh pasar dipakai sebagai patokan,
lalu dikoreksi rekam jejak saham itu sendiri. Makin sedikit datanya, makin condong ke rata-rata pasar.

**Kategori setup.** Breakout (tembus high 20 hari dengan volume), Pullback (koreksi di uptrend),
Reversal (pantulan dari oversold), Momentum (tren naik dengan volume).

**Koreksi berita.** Sentimen berita sektor dan makro (dari judul berita Google News) menggeser peluang
paling banyak sekitar 4 poin dan 3 poin. Ini heuristik berbasis kata kunci, belum teruji, dan bisa keliru.

**Trading plan.** Entry dari zona confluence (S/R, RBS, Fibonacci, order block, FVG, moving average, area volume)
atau harga pasar untuk breakout dan momentum. Stop di bawah struktur, target di resistance berikutnya.
Plan dianggap *siap dijalankan* jika R:R minimal 2, entry terjangkau, dan stop tidak lebih dari 10%.

**Batasan.**
- Data harian Yahoo Finance tertunda sekitar 15 menit dan hanya memuat saham yang masih tercatat,
  jadi hasil historis cenderung lebih optimis dari kenyataan.
- Aturan ARA/ARB belum dihitung. Slippage saham sepi tidak ditiru.
- Peluang adalah statistik masa lalu, bukan jaminan. Ini alat bantu, bukan saran keuangan.
"""
    )
