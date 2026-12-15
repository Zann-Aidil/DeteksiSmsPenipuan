import argparse
from pathlib import Path

from src.latih_model_sms import latih_dan_bandingkan_model, prediksi_pesan_baru


def jalankan_prediksi_teks(teks: str, jalur_csv: Path | None = None) -> dict[str, str]:
    akar = Path(__file__).resolve().parents[1]
    sumber = jalur_csv or (akar / "data" / "sampel_pesan_sms.csv")
    hasil_latih = latih_dan_bandingkan_model(sumber)
    keluaran = prediksi_pesan_baru(hasil_latih["pipeline"], [teks])
    return keluaran[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Uji klasifikasi satu pesan SMS dari terminal.")
    parser.add_argument("pesan", help="Teks pesan singkat yang ingin diperiksa")
    args = parser.parse_args()
    hasil = jalankan_prediksi_teks(args.pesan)
    print(f"Kategori terdeteksi: {hasil['prediksi_kelas']}")


if __name__ == "__main__":
    main()
