"""
BabbleBand: Infant Cry Screening Prototype for Parents (5-Class ML Edition)
CamTech University — FENG i-Hub Virtubiz Internship Programme
"""

import hashlib
import io
import time
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import soundfile as sf
import streamlit as st

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

CRY_CLASSES = ["belly_pain", "burping", "discomfort", "hungry", "tired"]
MODEL_CACHE_PATH = Path(__file__).parent / "babbleband_cry_model.joblib"


# ==============================================================================
# PAGE CONFIGURATION & CLEAN STYLING
# ==============================================================================
st.set_page_config(
    page_title="BabbleBand | Parent Infant Cry Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .top-notice {
        background-color: rgba(217, 119, 6, 0.12);
        border-left: 4px solid #d97706;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.90rem;
        margin-bottom: 14px;
    }
    .privacy-pill {
        background-color: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 8px 14px;
        border-radius: 8px;
        font-size: 0.88rem;
        margin-bottom: 18px;
    }
    .empty-state-box {
        background-color: rgba(148, 163, 184, 0.10);
        border: 1px dashed rgba(148, 163, 184, 0.5);
        border-radius: 10px;
        padding: 36px 24px;
        text-align: center;
        margin-top: 12px;
    }
    .outcome-routine {
        background-color: rgba(37, 99, 235, 0.10);
        border-left: 6px solid #2563eb;
        border-radius: 8px;
        padding: 18px 20px;
        margin-bottom: 18px;
    }
    .outcome-elevated {
        background-color: rgba(220, 38, 38, 0.12);
        border-left: 6px solid #dc2626;
        border-radius: 8px;
        padding: 18px 20px;
        margin-bottom: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# PRIVACY & AUDIO PREPROCESSING (SILENCE TRIMMING + NORMALIZATION)
# ==============================================================================
def generate_anonymous_session_id(seed_text: str) -> str:
    digest = hashlib.sha256(f"{seed_text}-{time.time()}".encode("utf-8")).hexdigest()[:8].upper()
    return f"BB-2026-{digest}"


def preprocess_cry_audio(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    if len(y) == 0:
        return y
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) < int(sr * 0.35):
        y_trimmed = y
    max_val = np.max(np.abs(y_trimmed))
    if max_val > 0:
        y_trimmed = (y_trimmed / max_val) * 0.9
    return y_trimmed.astype(np.float32)


def sanitize_audio_in_memory(audio_bytes: bytes, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    buffer = io.BytesIO(audio_bytes)
    y, sr = librosa.load(buffer, sr=target_sr, mono=True)
    return preprocess_cry_audio(y, sr), sr


# ==============================================================================
# ACOUSTIC FEATURE EXTRACTION (161 MFCC + SPECTRAL TIMBRE FEATURES)
# ==============================================================================
def extract_ml_feature_vector(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    y_clean = preprocess_cry_audio(y, sr)

    mfcc = librosa.feature.mfcc(y=y_clean, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    mfcc_max = np.max(mfcc, axis=1)

    delta_mfcc = librosa.feature.delta(mfcc[:13])
    delta_mean = np.mean(delta_mfcc, axis=1)
    delta_std = np.std(delta_mfcc, axis=1)

    spec_contrast = np.mean(librosa.feature.spectral_contrast(y=y_clean, sr=sr), axis=1)
    centroid = librosa.feature.spectral_centroid(y=y_clean, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_clean, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y_clean, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y_clean)[0]
    rms = librosa.feature.rms(y=y_clean)[0]
    rms_mod = float(np.std(rms) / (np.mean(rms) + 1e-8))

    scalars = np.array([
        np.mean(centroid), np.std(centroid),
        np.mean(bandwidth), np.std(bandwidth),
        np.mean(rolloff),
        np.mean(zcr), np.std(zcr),
        rms_mod,
    ])

    return np.concatenate([
        mfcc_mean, mfcc_std, mfcc_max,
        delta_mean, delta_std,
        spec_contrast, scalars,
    ]).astype(np.float32)


def extract_clinical_biomarkers(y: np.ndarray, sr: int = 16000) -> dict:
    y_clean = preprocess_cry_audio(y, sr)

    f0 = librosa.yin(y_clean, fmin=250, fmax=750, sr=sr)
    rms = librosa.feature.rms(y=y_clean)[0]
    voiced_mask = (rms > np.percentile(rms, 40)) & (f0 > 260) & (f0 < 740)
    voiced_f0 = f0[voiced_mask] if np.any(voiced_mask) else f0[(f0 > 260) & (f0 < 740)]

    if len(voiced_f0) > 2:
        f0_median = float(np.median(voiced_f0))
        f0_max = float(np.percentile(voiced_f0, 90))
        periods = 1.0 / voiced_f0
        jitter_pct = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods) * 100.0)
    else:
        f0_median, f0_max, jitter_pct = 430.0, 510.0, 1.2

    voiced_rms = rms[voiced_mask] if np.any(voiced_mask) else rms
    if len(voiced_rms) > 2 and np.mean(voiced_rms) > 0:
        shimmer_pct = float(np.mean(np.abs(np.diff(voiced_rms))) / np.mean(voiced_rms) * 100.0)
    else:
        shimmer_pct = 3.5

    y_harm, y_perc = librosa.effects.hpss(y_clean)
    hnr_db = float(10.0 * np.log10((np.mean(y_harm ** 2) + 1e-12) / (np.mean(y_perc ** 2) + 1e-12)))

    mel_spec = librosa.feature.melspectrogram(y=y_clean, sr=sr, n_mels=64, fmax=8000)
    log_mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    return {
        "f0_mean": round(f0_median, 1),
        "f0_max": round(f0_max, 1),
        "jitter_pct": round(min(jitter_pct, 15.0), 2),
        "shimmer_pct": round(min(shimmer_pct, 25.0), 2),
        "hnr_db": round(hnr_db, 2),
        "log_mel_db": log_mel_db,
    }


# ==============================================================================
# DATASET AUTO-DISCOVERY & BALANCED 5-CLASS ML TRAINING
# ==============================================================================
def find_donateacry_corpus() -> str:
    home = Path.home()
    candidates = [
        Path(__file__).parent / "donateacry_corpus",
        home / "Documents" / "Test Demo Soound" / "donateacry_corpus",
        home / "OneDrive" / "Documents" / "Test Demo Soound" / "donateacry_corpus",
        home / "Documents" / "donateacry_corpus",
        home / "OneDrive" / "Documents" / "donateacry_corpus",
        home / "Desktop" / "donateacry_corpus",
        home / "Downloads" / "donateacry_corpus",
    ]
    for path in candidates:
        if path.is_dir() and all((path / cls).is_dir() for cls in CRY_CLASSES):
            return str(path)
    return ""


def balance_classes_smote_like(X: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target_count = int(np.max(counts))

    X_bal = [X]
    y_bal = [y]

    for cls, count in zip(classes, counts):
        if count >= target_count:
            continue
        cls_samples = X[y == cls]
        needed = target_count - count
        synth = []
        for _ in range(needed):
            idx_a = rng.integers(0, count)
            idx_b = rng.integers(0, count)
            alpha = rng.uniform(0.15, 0.85)
            noise = rng.normal(0, 0.015, size=X.shape[1]) * np.std(cls_samples, axis=0)
            sample = alpha * cls_samples[idx_a] + (1.0 - alpha) * cls_samples[idx_b] + noise
            synth.append(sample)
        X_bal.append(np.array(synth, dtype=np.float32))
        y_bal.append(np.full(needed, cls, dtype=y.dtype))

    return np.vstack(X_bal), np.concatenate(y_bal)


def train_and_cache_cry_model(corpus_dir: str) -> dict | None:
    corpus_path = Path(corpus_dir)
    if not corpus_path.is_dir():
        return None

    audio_files = []
    for cls_idx, cls_name in enumerate(CRY_CLASSES):
        cls_folder = corpus_path / cls_name
        if cls_folder.is_dir():
            for wav_file in sorted(cls_folder.glob("*.wav")):
                audio_files.append((wav_file, cls_idx))

    if len(audio_files) < 20:
        return None

    progress = st.progress(0, text="Training 5-Class Infant Cry ML Model on donateacry_corpus...")
    X_list, y_list = [], []

    for i, (wav_path, cls_idx) in enumerate(audio_files):
        try:
            y_wav, sr = librosa.load(str(wav_path), sr=16000, mono=True)
            feat = extract_ml_feature_vector(y_wav, sr)
            X_list.append(feat)
            y_list.append(cls_idx)
        except Exception:
            pass
        if (i + 1) % 15 == 0 or (i + 1) == len(audio_files):
            pct = int(((i + 1) / len(audio_files)) * 100)
            progress.progress(pct, text=f"Extracting acoustic features: {i + 1}/{len(audio_files)} files...")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    X_bal, y_bal = balance_classes_smote_like(X, y)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", ExtraTreesClassifier(
            n_estimators=350,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_bal, y_bal, cv=cv, scoring="accuracy")
    model.fit(X_bal, y_bal)

    bundle = {
        "model": model,
        "classes": CRY_CLASSES,
        "num_files": len(X),
        "cv_accuracy": round(float(np.mean(cv_scores)) * 100.0, 1),
        "corpus_dir": str(corpus_path),
    }
    joblib.dump(bundle, MODEL_CACHE_PATH)
    progress.empty()
    return bundle


@st.cache_resource(show_spinner=False)
def get_trained_cry_model(corpus_dir: str) -> dict | None:
    if MODEL_CACHE_PATH.exists():
        try:
            bundle = joblib.load(MODEL_CACHE_PATH)
            if isinstance(bundle, dict) and "model" in bundle:
                return bundle
        except Exception:
            pass
    if corpus_dir:
        return train_and_cache_cry_model(corpus_dir)
    return None


@st.cache_resource(show_spinner="Loading Hugging Face Audio Spectrogram Transformer...")
def load_hf_cry_model():
    if not TRANSFORMERS_AVAILABLE:
        return None
    try:
        return hf_pipeline("audio-classification", model="captaainal/baby-cry-ast", device=-1)
    except Exception:
        return None


def analyze_cry_audio(
    y: np.ndarray,
    sr: int,
    biomarkers: dict,
    ml_bundle: dict | None,
    use_live_hf: bool,
    threshold: float,
) -> dict:
    cause_scores = None
    engine_label = "Fallback Acoustic Heuristic"

    if use_live_hf:
        classifier = load_hf_cry_model()
        if classifier is not None:
            try:
                preds = classifier({"raw": y, "sampling_rate": sr}, top_k=5)
                cause_scores = {p["label"]: round(float(p["score"]), 3) for p in preds}
                engine_label = "Live Hugging Face AST (captaainal/baby-cry-ast)"
            except Exception:
                cause_scores = None

    if cause_scores is None and ml_bundle is not None:
        feat = extract_ml_feature_vector(y, sr).reshape(1, -1)
        probs = ml_bundle["model"].predict_proba(feat)[0]
        cause_scores = {cls: round(float(p), 3) for cls, p in zip(ml_bundle["classes"], probs)}
        engine_label = f"Trained 5-Class MFCC Ensemble ({ml_bundle['num_files']} Donate-a-Cry files)"

    if cause_scores is None:
        f0 = biomarkers["f0_mean"]
        jitter = biomarkers["jitter_pct"]
        shimmer = biomarkers["shimmer_pct"]
        hnr = biomarkers["hnr_db"]
        logits = np.array([
            max(0.1, (f0 - 470.0) / 80.0 + (jitter - 1.5) * 0.6),
            max(0.1, (4.0 - hnr) / 5.0 + (465.0 - abs(f0 - 440.0)) / 300.0),
            max(0.1, (shimmer - 4.0) / 5.0 + (f0 - 450.0) / 140.0),
            max(0.1, 1.3 - abs(f0 - 475.0) / 95.0 + max(0.0, hnr) * 0.08),
            max(0.1, (460.0 - f0) / 75.0 + (2.0 - jitter) * 0.35),
        ])
        exp_scores = np.exp(logits - np.max(logits))
        probs = exp_scores / np.sum(exp_scores)
        cause_scores = {lbl: round(float(p), 3) for lbl, p in zip(CRY_CLASSES, probs)}

    top_cry_type = max(cause_scores, key=cause_scores.get)

    f0_norm = np.clip((biomarkers["f0_mean"] - 420.0) / 200.0, 0.0, 1.0)
    jitter_norm = np.clip((biomarkers["jitter_pct"] - 1.2) / 3.0, 0.0, 1.0)
    pain_prob = cause_scores.get("belly_pain", 0.0)
    risk_score = round(float(np.clip(0.40 * f0_norm + 0.25 * jitter_norm + 0.35 * pain_prob, 0.0, 1.0)), 2)

    flagged = (risk_score >= threshold) or (top_cry_type == "belly_pain" and pain_prob >= 0.45)

    return {
        "engine": engine_label,
        "cause_scores": cause_scores,
        "risk_score": risk_score,
        "threshold": threshold,
        "flagged": flagged,
        "status_title": (
            "Early Warning Sign — Visit Hospital for a Pediatric Check-Up"
            if flagged
            else "Routine Monitoring — Typical Baby Cry Pattern"
        ),
        "guidance_text": (
            "Higher vocal pitch and distress markers were detected in your baby's cry. "
            "We recommend visiting the hospital so a pediatrician can check your baby early."
            if flagged
            else "Your baby's cry pitch and sound patterns are within routine ranges. Continue regular milestone check-ups."
        ),
    }


# ==============================================================================
# MAIN CLEAN DASHBOARD
# ==============================================================================
def main():
    st.title("🩺 BabbleBand: Early Cry Screening for Parents")
    st.markdown(
        '<div class="top-notice">'
        "⚠️ <strong>Parent Screening Aid:</strong> Helps parents notice early warning signs at home — not a medical diagnosis."
        "</div>",
        unsafe_allow_html=True,
    )

    auto_corpus_path = find_donateacry_corpus()

    with st.sidebar:
        st.header("Baby Cry Audio")

        uploaded_audio = st.file_uploader(
            "Upload Baby Cry Recording (.wav)",
            type=["wav", "mp3", "ogg", "flac"],
            help="Upload a .wav file from belly_pain, burping, discomfort, hungry, or tired",
        )

        st.divider()
        with st.expander("⚙️ ML Model & Dataset Settings", expanded=(not bool(auto_corpus_path) and not MODEL_CACHE_PATH.exists())):
            corpus_dir = st.text_input(
                "Donate-a-Cry Folder Path",
                value=auto_corpus_path,
                placeholder=r"C:\Users\...\donateacry_corpus",
            )
            if st.button("🔄 Retrain ML Model on Folder"):
                if MODEL_CACHE_PATH.exists():
                    MODEL_CACHE_PATH.unlink()
                st.cache_resource.clear()
                st.rerun()

            risk_threshold = st.slider("Alert Threshold", 0.30, 0.80, 0.50, 0.02)
            use_live_hf = st.checkbox("Use Live Hugging Face AST Model", value=False)

    # Load or train 5-class ML model
    ml_bundle = get_trained_cry_model(corpus_dir)

    with st.sidebar:
        if ml_bundle is not None:
            st.success(f"✅ 5-Class ML Active ({ml_bundle['num_files']} files | {ml_bundle['cv_accuracy']}% CV)")
        else:
            st.warning("⚠️ Paste your `donateacry_corpus` folder path above to activate 5-class ML training.")

    # --------------------------------------------------------------------------
    # EMPTY STATE: WAIT UNTIL PARENT UPLOADS AN AUDIO FILE
    # --------------------------------------------------------------------------
    if uploaded_audio is None:
        st.markdown(
            '<div class="privacy-pill">'
            "🔒 <strong>Family Privacy Protected:</strong> Audio is checked in memory only — "
            "file metadata is removed automatically and no personal information is saved."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="empty-state-box">
                <h3 style="margin-top:0;">Ready to Check Your Baby's Cry</h3>
                <p style="font-size:1.0rem; max-width:620px; margin:10px auto;">
                    Click <strong>Browse files</strong> in the left sidebar to upload a <code>.wav</code> cry recording
                    (supports <code>belly_pain</code>, <code>burping</code>, <code>discomfort</code>,
                    <code>hungry</code>, and <code>tired</code>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # --------------------------------------------------------------------------
    # RUN SCREENING AFTER FILE UPLOAD
    # --------------------------------------------------------------------------
    raw_y, sr = sanitize_audio_in_memory(uploaded_audio.read(), target_sr=16000)
    file_label = uploaded_audio.name
    session_id = generate_anonymous_session_id(file_label)

    biomarkers = extract_clinical_biomarkers(raw_y, sr)
    result = analyze_cry_audio(
        raw_y, sr, biomarkers, ml_bundle=ml_bundle, use_live_hf=use_live_hf, threshold=risk_threshold
    )
    top_cry_type = max(result["cause_scores"], key=result["cause_scores"].get)

    # Privacy Pill
    st.markdown(
        f'<div class="privacy-pill">'
        f"🔒 <strong>Family Privacy Protected:</strong> Session <code>{session_id}</code> &nbsp;•&nbsp; "
        f"Metadata removed in memory &nbsp;•&nbsp; Zero personal identity saved"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Screening Outcome Banner
    card_style = "outcome-elevated" if result["flagged"] else "outcome-routine"
    st.markdown(
        f'<div class="{card_style}">'
        f"<h3 style='margin:0 0 6px 0;'>{result['status_title']}</h3>"
        f"<p style='margin:0; font-size:1.0rem;'>{result['guidance_text']}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # 3 Clean Metric Cards
    m1, m2, m3 = st.columns(3)
    m1.metric("Detected Cry Type (5-Class)", top_cry_type, f"{result['cause_scores'][top_cry_type]*100:.0f}% confidence")
    m2.metric("Median Cry Pitch (F0)", f"{biomarkers['f0_mean']} Hz", "Typical: 350–500 Hz")
    m3.metric("Early Alert Score", f"{result['risk_score']:.2f}", f"Alert Threshold: {result['threshold']:.2f}")

    st.divider()

    # Audio Playback + Spectrogram + 5-Class Chart
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("1. Listen to Baby Cry Recording")
        st.caption(f"File: **{file_label}** | Model: {result['engine']}")
        buf_audio = io.BytesIO()
        sf.write(buf_audio, raw_y, sr, format="WAV")
        st.audio(buf_audio.getvalue(), format="audio/wav")

        st.subheader("2. Cry Sound Frequency Map")
        hop_times = librosa.frames_to_time(np.arange(biomarkers["log_mel_db"].shape[1]), sr=sr)
        fig_spec = go.Figure(
            go.Heatmap(z=biomarkers["log_mel_db"], x=hop_times, colorscale="Magma", showscale=False)
        )
        fig_spec.update_layout(
            xaxis_title="Time (seconds)",
            yaxis_title="Frequency Band",
            height=220,
            margin=dict(l=10, r=10, t=10, b=30),
        )
        st.plotly_chart(fig_spec, width="stretch")

    with col_right:
        st.subheader("3. 5-Class Cry Pattern Breakdown")
        cause_df = pd.DataFrame(
            {
                "Cry Type": list(result["cause_scores"].keys()),
                "Confidence": list(result["cause_scores"].values()),
            }
        ).sort_values("Confidence", ascending=True)

        fig_causes = go.Figure(
            go.Bar(
                x=cause_df["Confidence"],
                y=cause_df["Cry Type"],
                orientation="h",
                marker_color="#10b981",
                text=[f"{p*100:.0f}%" for p in cause_df["Confidence"]],
                textposition="outside",
            )
        )
        fig_causes.update_layout(
            xaxis=dict(range=[0, 1.15], title="Model Confidence"),
            height=340,
            margin=dict(l=10, r=20, t=10, b=30),
        )
        st.plotly_chart(fig_causes, width="stretch")


if __name__ == "__main__":
    main()