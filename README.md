# Eksperimen_SML_Okky-Puspaningrum

Eksperimen dan otomatisasi preprocessing dataset **Water Potability** (klasifikasi kelayakan air minum).

```
Eksperimen_SML_Okky-Puspaningrum
├── .github/workflows/preprocessing.yml      # GitHub Actions (Advance)
├── water_potability_raw/                    # dataset mentah
└── preprocessing/
    ├── Eksperimen_Okky-Puspaningrum.ipynb   # eksperimen manual (EDA + preprocessing)
    ├── automate_Okky-Puspaningrum.py        # otomatisasi preprocessing (Skilled)
    └── water_potability_preprocessing/      # dataset siap latih (hasil otomatisasi)
```

Menjalankan secara lokal:

```bash
pip install pandas==2.2.3 numpy==1.26.4 scikit-learn==1.5.2
cd preprocessing
python automate_Okky-Puspaningrum.py
```

Workflow berjalan otomatis ketika dataset mentah atau skrip preprocessing berubah (atau manual lewat tab *Actions → Run workflow*), lalu meng-commit dataset terbaru dan mengunggahnya sebagai artefak.
