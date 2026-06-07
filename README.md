# Segmentasi Pembuluh Darah Retina menggunakan Segment Anything Model (SAM) Adaptif

Repositori ini mendokumentasikan proses adaptasi dan *fine-tuning* model **Segment Anything Model (SAM)** (khususnya *weights* MedSAM ViT-B) untuk tugas segmentasi pembuluh darah pada citra fundus retina. Pendekatan yang digunakan memanfaatkan Low-Rank Adaptation (LoRA) pada bagian *image encoder* model.

Fokus utama dari repositori ini adalah melakukan studi ablasi (*ablation study*) 2x2 yang membandingkan performa model berdasarkan kombinasi tipe *Prompt* dan fungsi *Loss*.

## 📊 Dataset
Proyek ini menggunakan dataset publik: `nikitamanaenkov/fundus-image-dataset-for-vessel-segmentation`.
Struktur data yang digunakan:
* **Original:** Citra fundus RGB (`{id}_A.png`).
* **Ground truth:** Citra mask biner segmentasi pembuluh darah (`{id}_A.png`).

Pembagian set data terdiri dari 480 citra untuk *training*, 120 citra untuk validasi, dan 175 citra untuk pengujian (*test*).

## 🔬 Kondisi Eksperimen (Ablation Study)
Terdapat 4 kondisi eksperimen utama yang dijalankan di dalam skrip pelatihan (`train.py`):

1. **C1-A:** Menggunakan prompt *Bounding Box* dengan fungsi loss Dice+BCE (Sebagai *Baseline* arsitektur bergaya MedSAM).
2. **C1-B:** Menggunakan prompt *Centerline Points* (5 titik) dengan fungsi loss Dice+BCE[cite: 1].
3. **C1-C:** Menggunakan prompt *Bounding Box* dengan penambahan fungsi loss topologi (clDice)[cite: 1].
4. **C1-D:** Menggunakan prompt *Centerline Points* dengan fungsi loss gabungan clDice (Metode yang diusulkan)[cite: 1].

## 🛠️ Kebutuhan Sistem & Instalasi
Eksperimen ini dijalankan menggunakan akselerasi GPU (CUDA)[cite: 1]. Pastikan Anda telah menginstal *library* berikut:

```bash
# Instal PyTorch dengan dukungan CUDA
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

# Instal dependencies Segment Anything
pip install git+[https://github.com/facebookresearch/segment-anything.git](https://github.com/facebookresearch/segment-anything.git)

# Instal library pengolahan data dan citra pendukung
pip install opencv-python scikit-image scikit-learn scipy matplotlib tqdm gdown

# Adaptasi MedSAM Berbasis Prompt dan Fungsi Loss Topologi untuk Segmentasi Pembuluh Darah Retina: Studi Ablasi 2x2

Repositori ini berisi implementasi lengkap untuk melakukan *fine-tuning* pada **Segment Anything Model (SAM)**—khususnya menggunakan bobot *pre-trained* **MedSAM (ViT-B)**—untuk tugas segmentasi pembuluh darah pada citra fundus retina. 

Proyek ini menerapkan metode **Low-Rank Adaptation (LoRA)** pada komponen *image encoder* untuk menjaga efisiensi komputasi, serta mengeksplorasi pengaruh variasi tipe *prompt* (Bounding Box vs Centerline Points) dan fungsi *loss* berbasis topologi (*clDice*).

---

## 📋 Laporan Hasil Eksperimen (Ablation Study)

Eksperimen ini dirancang sebagai studi ablasi 2x2 untuk mengevaluasi kombinasi terbaik antara interaksi pengguna (*prompting*) dan optimasi struktural (*loss function*). 

Berikut adalah ringkasan performa model pada set data pengujian (*Test Set*) setelah konvergensi:

{
  "condition": "C1-A",
  "test": {
    "dice": {
      "mean": 0.7162063820872988,
      "std": 0.05745779055302505
    },
    "cldice": {
      "mean": 0.7401289753402982,
      "std": 0.0730423420856919
    },
    "sensitivity": {
      "mean": 0.7005850360223225,
      "std": 0.06930604925342151
    },
    "specificity": {
      "mean": 0.9809716221264431,
      "std": 0.004558690608677584
    },
    "auc": {
      "mean": 0.9707708137530254,
      "std": 0.009509728502761576
    },
    "hd95": {
      "mean": 70.95247592778098,
      "std": 88.039132820669
    }
  }
}

{
  "condition": "C1-B",
  "test": {
    "dice": {
      "mean": 0.7193966151986804,
      "std": 0.060802308681689864
    },
    "cldice": {
      "mean": 0.7470873496362141,
      "std": 0.07505622350923521
    },
    "sensitivity": {
      "mean": 0.703868618437222,
      "std": 0.0726519957042488
    },
    "specificity": {
      "mean": 0.9809185130255563,
      "std": 0.005307547209908803
    },
    "auc": {
      "mean": 0.9716316623232478,
      "std": 0.011620817066115638
    },
    "hd95": {
      "mean": 59.67708622523432,
      "std": 60.80080097489487
    }
  }
}

{
  "condition": "C1-C",
  "test": {
    "dice": {
      "mean": 0.7193048021623066,
      "std": 0.0598231372347997
    },
    "cldice": {
      "mean": 0.7485775732142584,
      "std": 0.0740423939423062
    },
    "sensitivity": {
      "mean": 0.704535899928638,
      "std": 0.07323265120844198
    },
    "specificity": {
      "mean": 0.9809408480780465,
      "std": 0.004754227820020681
    },
    "auc": {
      "mean": 0.9719781696975957,
      "std": 0.00928959269489177
    },
    "hd95": {
      "mean": 60.4163315225186,
      "std": 56.116623336843695
    }
  }
}

{
  "condition": "C1-D",
  "test": {
    "dice": {
      "mean": 0.7185918968064444,
      "std": 0.056852454880125705
    },
    "cldice": {
      "mean": 0.7477193840912411,
      "std": 0.07162971160724112
    },
    "sensitivity": {
      "mean": 0.7121278780698777,
      "std": 0.06838519799582121
    },
    "specificity": {
      "mean": 0.9799788161686489,
      "std": 0.004746917649099921
    },
    "auc": {
      "mean": 0.9712447301838181,
      "std": 0.010296370416255383
    },
    "hd95": {
      "mean": 69.03056740343959,
      "std": 87.87130418766989
    }
  }
}
