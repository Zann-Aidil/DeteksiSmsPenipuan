# DeteksiSmsPenipuan

Repositori sederhana untuk melatih model klasifikasi pesan singkat berbahasa Indonesia menggunakan ekstraksi fitur TF-IDF dan algoritma Multinomial Naive Bayes serta Logistic Regression di Python sehingga teks pesan mentah dapat dikelompokkan menjadi kategori normal, promosi, atau indikasi penipuan.

## Alur Pelatihan

- Pembersihan karakter tanda baca dan penerjemahan kode database (`SMS-NRM`, `SMS-PRM`, `SMS-PNP`) menggunakan `src/pola_label_sms.py` sehingga label mentah menjadi kelas sasaran yang seragam.
- Pembobotan kata unigram serta bigram menggunakan `TfidfVectorizer` dan perbandingan skor F1 makro pada `src/latih_model_sms.py` sehingga pipeline terbaik dapat disimpan ke berkas `.joblib`.

## Cara Menjalankan di Lokal

Pasang pustaka yang dibutuhkan:

```bash
pip install -r requirements.txt
```

Jalankan pelatihan model pada data sampel (`36` baris seimbang, `27` data latih dan `9` data uji):

```bash
python -m src.latih_model_sms
```

Keluaran pada data sampel bawaan:

```text
Model terpilih: multinomial_nb
Metrik evaluasi: {'multinomial_nb': {'akurasi': 0.8889, 'f1_macro': 0.8857}, 'logistic_regression': {'akurasi': 0.8889, 'f1_macro': 0.8857}}
```

Jalankan pengujian unit:

```bash
python -m unittest discover -s tests -v
```

## Lisensi

Proyek ini menggunakan [BSD 3-Clause License](LICENSE).
