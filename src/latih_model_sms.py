from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.pola_label_sms import bersihkan_teks_sms, terjemahkan_kode_label


def muat_dataset_sms(jalur_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(jalur_csv)
    kolom_wajib = {"kode_label", "teks_pesan"}
    if not kolom_wajib.issubset(df.columns):
        raise ValueError("Kolom wajib kode_label dan teks_pesan tidak lengkap")
    df = df.dropna(subset=["kode_label", "teks_pesan"]).copy()
    df["teks_bersih"] = df["teks_pesan"].map(bersihkan_teks_sms)
    info_label = df["kode_label"].map(terjemahkan_kode_label)
    df["kelas"] = info_label.map(lambda x: str(x["kelas"]))
    df["target"] = info_label.map(lambda x: int(x["kode_angka"]))
    return df


def latih_dan_bandingkan_model(jalur_csv: Path, simpan_ke: Path | None = None) -> dict[str, object]:
    df = muat_dataset_sms(jalur_csv)
    x_train, x_test, y_train, y_test = train_test_split(
        df["teks_bersih"],
        df["kelas"],
        test_size=0.25,
        random_state=42,
        stratify=df["kelas"],
    )

    kandidat = {
        "multinomial_nb": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]),
    }

    ringkasan: dict[str, dict[str, float]] = {}
    model_terbaik = None
    nama_terbaik = ""
    skor_terbaik = -1.0

    for nama, pipa in kandidat.items():
        pipa.fit(x_train, y_train)
        pred = pipa.predict(x_test)
        acc = round(float(accuracy_score(y_test, pred)), 4)
        f1 = round(float(f1_score(y_test, pred, average="macro")), 4)
        ringkasan[nama] = {"akurasi": acc, "f1_macro": f1}
        if f1 > skor_terbaik:
            skor_terbaik = f1
            model_terbaik = pipa
            nama_terbaik = nama

    if simpan_ke is not None and model_terbaik is not None:
        simpan_ke.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_terbaik, simpan_ke)

    return {
        "jumlah_data": len(df),
        "jumlah_latih": len(x_train),
        "jumlah_uji": len(x_test),
        "model_terpilih": nama_terbaik,
        "metrik": ringkasan,
        "pipeline": model_terbaik,
    }


def prediksi_pesan_baru(pipeline: Pipeline, daftar_pesan: list[str]) -> list[dict[str, str]]:
    teks_bersih = [bersihkan_teks_sms(p) for p in daftar_pesan]
    hasil_kelas = pipeline.predict(teks_bersih)
    keluaran: list[dict[str, str]] = []
    for asli, kls in zip(daftar_pesan, hasil_kelas):
        keluaran.append({"pesan": asli, "prediksi_kelas": str(kls)})
    return keluaran


if __name__ == "__main__":
    akar = Path(__file__).resolve().parents[1]
    hasil = latih_dan_bandingkan_model(
        akar / "data" / "sampel_pesan_sms.csv",
        simpan_ke=akar / "models" / "deteksi_sms.joblib",
    )
    print("Model terpilih:", hasil["model_terpilih"])
    print("Metrik evaluasi:", hasil["metrik"])
