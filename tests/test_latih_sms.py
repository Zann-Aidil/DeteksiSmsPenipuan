from pathlib import Path
import tempfile
import unittest

from src.latih_model_sms import latih_dan_bandingkan_model, muat_dataset_sms, prediksi_pesan_baru
from src.pola_label_sms import bersihkan_teks_sms, terjemahkan_kode_label
from src.prediksi_cli import jalankan_prediksi_teks

AKAR = Path(__file__).resolve().parents[1]
CSV_SAMPEL = AKAR / "data" / "sampel_pesan_sms.csv"


class TestLatihDeteksiSms(unittest.TestCase):
    def test_pembersihan_dan_terjemahan_label(self) -> None:
        self.assertEqual(bersihkan_teks_sms("KLIK!! Link: Hadiah 100jt"), "klik link hadiah 100jt")
        info = terjemahkan_kode_label("sms-pnp")
        self.assertEqual(info["kelas"], "penipuan")
        self.assertEqual(info["kode_angka"], 2)
        with self.assertRaises(ValueError):
            terjemahkan_kode_label("SMS-ASAL")

    def test_muat_dataset_lengkap_tiga_kelas(self) -> None:
        df = muat_dataset_sms(CSV_SAMPEL)
        self.assertEqual(len(df), 36)
        self.assertEqual(set(df["kelas"]), {"normal", "promosi", "penipuan"})

    def test_latih_simpan_dan_prediksi_pesan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jalur_model = Path(tmp) / "model_uji.joblib"
            hasil = latih_dan_bandingkan_model(CSV_SAMPEL, simpan_ke=jalur_model)
            self.assertTrue(jalur_model.is_file())
            self.assertIn("multinomial_nb", hasil["metrik"])
            self.assertIn("logistic_regression", hasil["metrik"])
            contoh = [
                "Selamat anda memenangkan undian hadiah klik tautan kode otp sekarang",
                "Besok kuliah praktikum jaringan di ruang lab lantai dua",
            ]
            pred = prediksi_pesan_baru(hasil["pipeline"], contoh)
            self.assertEqual(pred[0]["prediksi_kelas"], "penipuan")
            self.assertEqual(pred[1]["prediksi_kelas"], "normal")

    def test_prediksi_langsung_lewat_fungsi_cli(self) -> None:
        hasil = jalankan_prediksi_teks("Diskon paket kuota belajar tiga puluh gigabyte khusus pelanggan baru", CSV_SAMPEL)
        self.assertEqual(hasil["prediksi_kelas"], "promosi")
