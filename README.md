# 🩺 BabbleBand: Early Infant Cry Acoustic Screening Prototype

An AI-powered at-home screening aid built for parents of infants aged **0–12 months** to detect early acoustic risk markers associated with neurodevelopmental delays and encourage timely hospital pediatric check-ups.

Developed by the **BabbleBand Team** — *CamTech University (FENG i-Hub Virtubiz Internship Programme)*.

---

## ✨ Key Features

- **5-Class Infant Cry Machine Learning:** Extracts 161 acoustic features (MFCCs, delta-MFCCs, spectral contrast, rolloff, and zero-crossing rate) classified via a balanced `ExtraTreesClassifier` ensemble.
- **Vocal Biomarker Analysis:** Measures fundamental frequency ($F_0$ median & 90th percentile), vocal-fold jitter, shimmer, harmonics-to-noise ratio (HNR), and Mel-frequency spectrograms.
- **Parent-Friendly Screening Guidance:** Translates acoustic metrics into clear **Routine Monitoring** vs. **Early Warning Sign** alerts without confusing clinical jargon.
- **Privacy-by-Design (Zero-PII):** Audio files are processed strictly in memory—file metadata is stripped automatically and zero personal or infant identity data is saved.

---

## 📋 What You Need Before Launching

Before running the app locally, make sure you have:

1. **Python 3.10 or higher** installed on your computer.
2. **Pre-Trained Model File (`babbleband_cry_model.joblib`):**
   - Because GitHub limits web uploads to 25 MB, ask the team lead for the **`babbleband_cry_model.joblib`** file (~30 MB) via Telegram or Google Drive and place it inside the main `babbleband-cry-screening` folder right next to `app.py`.
   - *(Alternative)* If you do not have the `.joblib` file, download the open-access **Donate-a-Cry Corpus** (`donateacry_corpus`, 457 `.wav` files) from Kaggle and paste its folder path into the app's sidebar settings to train the model locally.
3. **Sample `.wav` Test Recordings:**
   - Have at least two infant cry `.wav` files ready (one from `tired` or `hungry`, and one from `belly_pain`) to test both screening states.

---

## 🚀 Step-by-Step Setup & Launch Guide

### 1. Clone the Repository
Open your terminal (or VS Code terminal) and run:
```bash
git clone [https://github.com/longhengchheng/babbleband-cry-screening.git](https://github.com/longhengchheng/babbleband-cry-screening.git)
cd babbleband-cry-screening
```

### 2. Create and Activate a Virtual Environment
**On Windows (PowerShell / Command Prompt):**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Libraries
```bash
pip install -r requirements.txt
```

### 4. Add the Pre-Trained Model File
Copy **`babbleband_cry_model.joblib`** into your `babbleband-cry-screening` folder so your directory looks like this:
```text
babbleband-cry-screening/
├── app.py                        # Main Streamlit dashboard & signal processing
├── babbleband_cry_model.joblib   # Pre-trained 5-class ML model (add locally)
├── requirements.txt              # Python package dependencies
├── .gitignore                    # Excludes local venv and media files
└── README.md                     # Project documentation
```

### 5. Launch the Dashboard
```bash
streamlit run app.py
```
Your browser will automatically open **`http://localhost:8501`**.

---

## 🧪 How to Test the Screening Flow

1. **Verify Model Status:** Check the left sidebar to confirm the green badge **`✅ 5-Class ML Active (457 files)`** is displayed.
2. **Test a Routine Cry:**
   - Click **Browse files** in the left sidebar and upload a `.wav` file from the **`tired`** or **`hungry`** category.
   - Confirm that the median cry pitch ($F_0$) falls within the typical **350–500 Hz** range and displays a blue **Routine Monitoring** card.
3. **Test an Early Warning Alert:**
   - Upload a high-distress `.wav` file from the **`belly_pain`** category.
   - Confirm that elevated pitch and vocal instability trigger the red **Early Warning Sign — Visit Hospital for a Pediatric Check-Up** banner along with the spectrogram and 5-class confidence breakdown.

---

## ⚠️ Clinical & Research Disclaimer

- **Screening Aid Only:** BabbleBand is an early home-screening prototype for parents and **not a medical diagnostic device**. Always consult a qualified pediatrician for clinical evaluation.
- **Secondary Dataset Proxy:** Prior to hospital ethics approval and clinical neurodevelopmental data collection, this prototype uses the public **Donate-a-Cry** dataset (`457` `.wav` files) and treats high-pitch acute distress (`belly_pain` acoustics) as a technical proxy for abnormal vocal biomarkers ($F_0 > 500\text{ Hz}$ and elevated jitter).
