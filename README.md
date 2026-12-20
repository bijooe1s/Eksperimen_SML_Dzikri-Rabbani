# Eksperimen_SML_Dzikri-Rabbani

Eksperimen dan otomatisasi preprocessing dataset **Heart Disease UCI** untuk proyek akhir Dicoding *Membangun Sistem Machine Learning* (Kriteria 1 - Advance).

## Struktur
- `heart_disease_raw/heart_disease_raw.csv`: Dataset mentah gabungan (Cleveland, Hungarian, Switzerland, VA).
- `preprocessing/Eksperimen_Dzikri-Rabbani.ipynb`: Notebook eksperimen manual (Data Loading, EDA, Preprocessing).
- `preprocessing/automate_Dzikri-Rabbani.py`: Skrip otomatisasi preprocessing.
- `preprocessing/heart_disease_preprocessing/`: Hasil dataset bersih (`train.csv` dan `test.csv`).
- `.github/workflows/preprocessing.yml`: GitHub Actions workflow untuk menjalankan preprocessing otomatis.
