import re

PETA_LABEL_SMS = {
    "SMS-NRM": {"kelas": "normal", "kode_angka": 0, "tindakan": "Tampilkan di kotak masuk utama"},
    "SMS-PRM": {"kelas": "promosi", "kode_angka": 1, "tindakan": "Kelompokkan ke tab penawaran"},
    "SMS-PNP": {"kelas": "penipuan", "kode_angka": 2, "tindakan": "Tandai peringatan bahaya tautan"},
}


def bersihkan_teks_sms(teks: str) -> str:
    bersih = re.sub(r"[^a-z0-9\s-]", " ", str(teks).lower())
    return re.sub(r"\s+", " ", bersih).strip()


def terjemahkan_kode_label(kode_label: str) -> dict[str, object]:
    kunci = str(kode_label).strip().upper()
    if kunci not in PETA_LABEL_SMS:
        raise ValueError(f"Kode label tidak dikenali: {kode_label}")
    return dict(PETA_LABEL_SMS[kunci])
