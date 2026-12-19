"""Alokasi portofolio berbasis risiko (fractional Kelly + batas konsentrasi)."""
import pandas as pd

# kelly = pecahan dari Kelly penuh; risiko_maks = batas risiko per posisi (% modal);
# heat = batas total risiko semua posisi jika semua stop kena (% modal)
PROFIL = {
    "Konservatif": {"kelly": 0.05, "risiko_maks": 0.75, "heat": 3.0, "maks_posisi": 5},
    "Moderat": {"kelly": 0.10, "risiko_maks": 1.0, "heat": 5.0, "maks_posisi": 8},
    "Agresif": {"kelly": 0.15, "risiko_maks": 1.5, "heat": 8.0, "maks_posisi": 10},
}
EKSPOSUR_REGIME = {"Bullish": 0.9, "Sideways": 0.6, "Bearish": 0.3}
B = 2.0  # rasio target:stop yang dipakai saat menghitung peluang


def kelly(p, b=B):
    return p - (1 - p) / b


def alokasi(
    kandidat,
    modal,
    profil,
    regime,
    mult_risiko=1.0,
    maks_per_saham=25.0,
    maks_per_sektor=40.0,
    fee_beli=0.15,
    fee_jual=0.25,
):
    """kandidat: list dict {kode, sektor, p, entry, stop, tp1}. Return (tabel, ringkasan, ditolak)."""
    prm = PROFIL[profil]
    rows, ditolak = [], []
    for k in sorted(kandidat, key=lambda x: -x["p"]):
        f = kelly(k["p"])
        rps = k["entry"] - k["stop"]
        if rps <= 0:
            ditolak.append((k["kode"], "Stop tidak valid"))
            continue
        if f <= 0:
            ditolak.append((k["kode"], "Peluang di bawah titik impas, tidak ada edge"))
            continue
        if len(rows) >= prm["maks_posisi"]:
            ditolak.append((k["kode"], "Melebihi jumlah posisi maksimal profil"))
            continue
        risk_pct = min(prm["kelly"] * f * 100, prm["risiko_maks"]) * mult_risiko
        lot = int((risk_pct / 100 * modal) // (rps * 100))
        rows.append(
            {
                "kode": k["kode"],
                "sektor": k.get("sektor") or "Tidak diketahui",
                "p": k["p"],
                "entry": k["entry"],
                "stop": k["stop"],
                "tp1": k.get("tp1"),
                "rps": rps,
                "risiko_target": risk_pct,
                "lot": lot,
            }
        )
    ringkas0 = {
        "eksposur_maks": EKSPOSUR_REGIME.get(regime, 0.6) * 100,
        "heat_maks": prm["heat"],
    }
    if not rows:
        return pd.DataFrame(), {**ringkas0, "nilai": 0, "eksposur": 0, "kas": modal, "risiko_rp": 0, "risiko_pct": 0, "per_sektor": {}}, ditolak

    df = pd.DataFrame(rows)
    df["kunci_sektor"] = [s if s != "Tidak diketahui" else k for s, k in zip(df["sektor"], df["kode"])]

    # 1) batas per saham
    maks_nilai = modal * maks_per_saham / 100
    df["lot"] = [min(l, int(maks_nilai // (e * 100))) for l, e in zip(df["lot"], df["entry"])]

    # 2) batas per sektor
    cap_sek = modal * maks_per_sektor / 100
    for _, g in df.groupby("kunci_sektor"):
        nilai = float((g["lot"] * 100 * g["entry"]).sum())
        if nilai > cap_sek > 0:
            f_sek = cap_sek / nilai
            df.loc[g.index, "lot"] = (g["lot"] * f_sek).astype(int)

    # 3) batas eksposur total dan total risiko (heat)
    nilai_tot = float((df["lot"] * 100 * df["entry"]).sum())
    risk_tot = float((df["lot"] * 100 * df["rps"]).sum())
    faktor = 1.0
    if nilai_tot > 0:
        faktor = min(
            1.0,
            EKSPOSUR_REGIME.get(regime, 0.6) * modal / nilai_tot,
            prm["heat"] / 100 * modal / max(risk_tot, 1),
        )
    if faktor < 1.0:
        df["lot"] = (df["lot"] * faktor).astype(int)

    # hasil akhir
    df["saham"] = df["lot"] * 100
    df["nilai"] = df["saham"] * df["entry"]
    df["bobot"] = df["nilai"] / modal * 100
    df["risiko_rp"] = df["saham"] * df["rps"]
    df["rugi_stop"] = (
        df["risiko_rp"]
        + df["nilai"] * fee_beli / 100
        + df["saham"] * df["stop"] * fee_jual / 100
    )
    df["risiko_pct"] = df["rugi_stop"] / modal * 100

    for _, r in df[df["lot"] < 1].iterrows():
        ditolak.append((r["kode"], "Porsi terlalu kecil untuk 1 lot dengan batas risiko dan modal ini"))
    df = df[df["lot"] >= 1].drop(columns=["kunci_sektor"]).reset_index(drop=True)

    nilai = float(df["nilai"].sum())
    ringkas = {
        **ringkas0,
        "nilai": nilai,
        "eksposur": nilai / modal * 100,
        "kas": modal - nilai,
        "risiko_rp": float(df["rugi_stop"].sum()),
        "risiko_pct": float(df["rugi_stop"].sum() / modal * 100),
        "per_sektor": (df.groupby("sektor")["nilai"].sum() / modal * 100).round(1).to_dict(),
    }
    return df, ringkas, ditolak
