"""Sentimen berita per sektor dan makro (Google News RSS + kamus kata sederhana)."""
import re
import urllib.parse
import xml.etree.ElementTree as ET

import requests

POSITIF = [
    "naik", "menguat", "melonjak", "laba", "untung", "tumbuh", "positif", "rekor",
    "optimis", "surplus", "dividen", "akumulasi", "net buy", "meningkat", "cerah",
    "pulih", "rebound", "melesat", "ekspansi", "kontrak baru", "target naik",
]
NEGATIF = [
    "turun", "melemah", "anjlok", "rugi", "negatif", "koreksi", "tekanan", "net sell",
    "defisit", "resesi", "gagal bayar", "suspensi", "merosot", "ambles", "pesimis",
    "memburuk", "terpuruk", "krisis", "gugatan", "pailit", "turun tajam", "jeblok",
]

# nama sektor (versi Yahoo Finance) -> (nama tampil, kata kunci pencarian berita)
SEKTOR = {
    "Financial Services": ("Keuangan", "saham perbankan keuangan"),
    "Energy": ("Energi", "saham batu bara migas energi"),
    "Basic Materials": ("Bahan Baku", "saham nikel emas tambang semen"),
    "Consumer Defensive": ("Konsumer Primer", "saham konsumer CPO ritel"),
    "Consumer Cyclical": ("Konsumer Siklikal", "saham otomotif ritel pariwisata"),
    "Industrials": ("Industri", "saham infrastruktur konstruksi logistik"),
    "Technology": ("Teknologi", "saham teknologi digital"),
    "Communication Services": ("Komunikasi", "saham telekomunikasi"),
    "Healthcare": ("Kesehatan", "saham farmasi rumah sakit"),
    "Real Estate": ("Properti", "saham properti"),
    "Utilities": ("Utilitas", "saham listrik utilitas energi terbarukan"),
}
QUERY_MAKRO = "IHSG rupiah suku bunga BI ekonomi Indonesia"


def nama_sektor(kunci):
    return SEKTOR.get(kunci, (kunci or "Tidak diketahui", ""))[0]


def skor_judul(judul):
    t = " " + re.sub(r"[^a-z0-9% ]", " ", judul.lower()) + " "
    p = sum(1 for w in POSITIF if f" {w} " in t)
    n = sum(1 for w in NEGATIF if f" {w} " in t)
    if p + n == 0:
        return 0.0
    return (p - n) / (p + n)


def skor_kelompok(judul_list):
    """Rata-rata skor, dikecilkan jika judulnya sedikit (shrinkage). Hasil -1..1."""
    if not judul_list:
        return 0.0
    return sum(skor_judul(j) for j in judul_list) / (len(judul_list) + 3)


def parse_rss(xml_text, maks=25):
    judul = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return judul
    for item in root.iter("item"):
        t = item.findtext("title")
        if t:
            t = re.sub(r"\s+-\s+[^-]+$", "", t.strip())  # buang " - Nama Media"
            judul.append(t)
        if len(judul) >= maks:
            break
    return judul


def ambil_judul(query, hari=3, timeout=8):
    q = urllib.parse.quote_plus(f"{query} when:{hari}d")
    url = f"https://news.google.com/rss/search?q={q}&hl=id&gl=ID&ceid=ID:id"
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return []
        return parse_rss(r.text)
    except Exception:
        return []


def ambil_semua():
    """Return {'makro': (skor, n), 'sektor': {kunci: (skor, n)}, 'contoh': {...}}."""
    hasil = {"sektor": {}, "contoh": {}}
    j = ambil_judul(QUERY_MAKRO)
    hasil["makro"] = (skor_kelompok(j), len(j))
    hasil["contoh"]["makro"] = j[:3]
    for kunci, (_, q) in SEKTOR.items():
        j = ambil_judul(q)
        hasil["sektor"][kunci] = (skor_kelompok(j), len(j))
        hasil["contoh"][kunci] = j[:3]
    return hasil
