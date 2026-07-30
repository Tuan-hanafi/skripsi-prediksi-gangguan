# ============================================================
# APLIKASI PREDIKSI GANGGUAN DISTRIBUSI LISTRIK
# PT PLN (Persero) UP3 Padang
# Algoritma: Random Forest & XGBoost | Metodologi: CRISP-DM
# ============================================================

import io
import os
import glob
import warnings
from datetime import time as dt_time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import shap

warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Prediksi Gangguan Distribusi Listrik - PLN UP3 Padang",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY_COLOR = "#0E4C92"

# Hyperparameter default (sesuai nilai yang digunakan pada notebook penelitian
# untuk pelatihan dengan seluruh data / full training)
DEFAULT_RF_PARAMS = dict(n_estimators=100, max_depth=15, min_samples_split=2, min_samples_leaf=4)
DEFAULT_XGB_PARAMS = dict(n_estimators=300, learning_rate=0.01, max_depth=5,
                           subsample=0.9, colsample_bytree=0.8)

RF_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}
XGB_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [5, 7, 9],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0],
    "scale_pos_weight": [1, 2, 3],
}

DROP_RAW_COLS = ["NO", "INPUT APKT", "KODE APKT", "NAMA RECLOSER",
                 "JAM DILEPAS", "Unnamed: 21", "Unnamed: 22", "Unnamed: 23"]

LEAKAGE_COLS = ["STATUS_TARGET", "JUMLAH_GANGGUAN", "TOTAL_ENS", "NAMA PENYULANG",
                "RATA_LAMA_PADAM", "MEDIAN_LAMA_PADAM", "MAX_LAMA_PADAM",
                "STD_LAMA_PADAM", "MIN_LAMA_PADAM"]


# ============================================================
# 2. DATA UNDERSTANDING & DATA PREPARATION (fungsi pipeline)
# Mengikuti alur notebook penelitian & metodologi CRISP-DM
# ============================================================

def convert_lama_padam(x):
    """Konversi kolom LAMA PADAM ke satuan menit (mendukung format time, timedelta, atau pecahan hari)."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, dt_time):
        return x.hour * 60 + x.minute + x.second / 60
    if isinstance(x, (int, float, np.floating, np.integer)):
        return float(x) * 24 * 60
    try:
        td = pd.to_timedelta(str(x))
        return td.total_seconds() / 60
    except Exception:
        return np.nan


@st.cache_data(show_spinner=False)
def load_raw_excel(file_bytes: bytes, sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)


@st.cache_data(show_spinner=False)
def get_sheet_names(file_bytes: bytes):
    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    return xls.sheet_names


@st.cache_data(show_spinner=False)
def clean_data(raw: pd.DataFrame, up_filter: str) -> pd.DataFrame:
    df = raw[raw["UP"] == up_filter].copy() if up_filter and up_filter != "(Semua)" else raw.copy()
    df = df.drop(columns=DROP_RAW_COLS, errors="ignore")
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    df = df.dropna(subset=["Tanggal"])
    df["LAMA_PADAM_MENIT"] = df["LAMA PADAM"].apply(convert_lama_padam)
    df = df.dropna(subset=["LAMA_PADAM_MENIT"])
    df["ENS"] = pd.to_numeric(df["ENS"], errors="coerce")
    df["BEBAN PADAM (A)"] = pd.to_numeric(df["BEBAN PADAM (A)"], errors="coerce")
    df["BEBAN MASUK (A)"] = pd.to_numeric(df["BEBAN MASUK (A)"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def feature_engineering_temporal(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TAHUN"] = df["Tanggal"].dt.year
    df["BULAN"] = df["Tanggal"].dt.month
    df["QUARTER"] = df["Tanggal"].dt.quarter
    df["HARI"] = df["Tanggal"].dt.day
    df["HARI_DALAM_MINGGU"] = df["Tanggal"].dt.dayofweek
    df["MINGGU_KE"] = df["Tanggal"].dt.isocalendar().week
    return df


def _pivot_top(df, col, prefix, topn, maxlen=None):
    if col not in df.columns:
        return pd.DataFrame()
    piv = df.pivot_table(index=["TAHUN", "BULAN", "NAMA PENYULANG"], columns=col,
                          values="ENS", aggfunc="count", fill_value=0)
    if piv.empty:
        return pd.DataFrame()
    valid = [c for c in piv.columns if isinstance(c, str) and str(c).strip() != ""]
    piv = piv[valid] if valid else piv
    if piv.empty:
        return pd.DataFrame()
    piv = piv.loc[:, piv.sum() > 0]
    if piv.empty:
        return pd.DataFrame()
    top = piv.sum().nlargest(min(topn, len(piv.columns))).index
    piv = piv[top]
    if maxlen:
        piv.columns = [f"{prefix}_{str(c)[:maxlen].replace(' ', '_')}" for c in piv.columns]
    else:
        piv.columns = [f"{prefix}_{str(c).replace(' ', '_')}" for c in piv.columns]
    return piv.reset_index()


@st.cache_data(show_spinner=False)
def aggregate_monthly(df: pd.DataFrame):
    monthly = df.groupby(["TAHUN", "BULAN", "NAMA PENYULANG"]).agg(
        JUMLAH_GANGGUAN=("STATUS", "count"),
        TOTAL_ENS=("ENS", "sum"),
        RATA_LAMA_PADAM=("LAMA_PADAM_MENIT", "mean"),
        RATA_BEBAN_PADAM=("BEBAN PADAM (A)", "mean"),
        RATA_BEBAN_MASUK=("BEBAN MASUK (A)", "mean"),
        MEDIAN_LAMA_PADAM=("LAMA_PADAM_MENIT", "median"),
        MAX_LAMA_PADAM=("LAMA_PADAM_MENIT", "max"),
        STD_LAMA_PADAM=("LAMA_PADAM_MENIT", "std"),
        MIN_LAMA_PADAM=("LAMA_PADAM_MENIT", "min"),
    ).reset_index()

    status_pivot = _pivot_top(df, "STATUS", "STATUS", 10)
    tipe_pivot = _pivot_top(df, "TIPE PADAM", "TIPE", 10)
    penyebab_pivot = _pivot_top(df, "PENYEBAB GANGGUAN", "PENYEBAB", 15, maxlen=20)
    indikasi_pivot = _pivot_top(df, "INDIKASI", "INDIKASI", 10, maxlen=15)

    dataset = monthly.copy()
    for piv in [status_pivot, tipe_pivot, penyebab_pivot, indikasi_pivot]:
        if not piv.empty:
            dataset = dataset.merge(piv, on=["TAHUN", "BULAN", "NAMA PENYULANG"], how="left")
    dataset = dataset.fillna(0)
    return dataset, monthly


@st.cache_data(show_spinner=False)
def add_lag_features(dataset: pd.DataFrame) -> pd.DataFrame:
    dataset = dataset.sort_values(["TAHUN", "BULAN"]).copy()
    for lag in [1, 2, 3]:
        for col in ["JUMLAH_GANGGUAN", "TOTAL_ENS", "RATA_LAMA_PADAM"]:
            dataset[f"{col}_LAG{lag}"] = dataset.groupby("NAMA PENYULANG")[col].shift(lag)
    for col in ["JUMLAH_GANGGUAN", "TOTAL_ENS"]:
        dataset[f"{col}_ROLLING3"] = dataset.groupby("NAMA PENYULANG")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )
    dataset = dataset.fillna(0)
    return dataset


@st.cache_data(show_spinner=False)
def make_target(dataset: pd.DataFrame):
    dataset = dataset.copy()
    thr_g = dataset["JUMLAH_GANGGUAN"].quantile(0.75)
    thr_e = dataset["TOTAL_ENS"].quantile(0.75)
    dataset["STATUS_TARGET"] = np.where(
        (dataset["JUMLAH_GANGGUAN"] >= thr_g) | (dataset["TOTAL_ENS"] >= thr_e), 1, 0
    )
    return dataset, thr_g, thr_e


@st.cache_data(show_spinner=False)
def prepare_xy(dataset: pd.DataFrame):
    le = LabelEncoder()
    dataset = dataset.copy()
    dataset["NAMA_PENYULANG_ENCODED"] = le.fit_transform(dataset["NAMA PENYULANG"])
    X = dataset.drop(columns=LEAKAGE_COLS, errors="ignore")
    y = dataset["STATUS_TARGET"]
    return X, y, le


@st.cache_data(show_spinner=False)
def temporal_split(X: pd.DataFrame, y: pd.Series):
    X = X.sort_values(["TAHUN", "BULAN"]).reset_index(drop=True)
    y = y.loc[X.index].reset_index(drop=True)
    n = len(X)
    train_end = int(n * 0.70)
    valid_end = int(n * 0.85)
    return (
        X.iloc[:train_end].reset_index(drop=True),
        X.iloc[train_end:valid_end].reset_index(drop=True),
        X.iloc[valid_end:].reset_index(drop=True),
        y.iloc[:train_end].reset_index(drop=True),
        y.iloc[train_end:valid_end].reset_index(drop=True),
        y.iloc[valid_end:].reset_index(drop=True),
    )


@st.cache_data(show_spinner=False)
def run_full_pipeline(file_bytes: bytes, sheet_name: str, up_filter: str):
    """Menjalankan seluruh tahap Data Understanding -> Data Preparation sesuai notebook."""
    raw = load_raw_excel(file_bytes, sheet_name)
    df_clean = clean_data(raw, up_filter)
    df_feat = feature_engineering_temporal(df_clean)
    dataset, monthly_raw = aggregate_monthly(df_feat)
    dataset_lag = add_lag_features(dataset)
    dataset_final, thr_g, thr_e = make_target(dataset_lag)
    X, y, le = prepare_xy(dataset_final)
    X_train, X_valid, X_test, y_train, y_valid, y_test = temporal_split(X, y)
    return {
        "raw": raw,
        "df_clean": df_clean,
        "df_feat": df_feat,
        "monthly_raw": monthly_raw,
        "dataset": dataset_final,
        "thr_gangguan": thr_g,
        "thr_ens": thr_e,
        "X": X, "y": y,
        "X_train": X_train, "X_valid": X_valid, "X_test": X_test,
        "y_train": y_train, "y_valid": y_valid, "y_test": y_test,
        "label_encoder": le,
    }


# ============================================================
# 3. MODELING (Random Forest & XGBoost) + SMOTE
# ============================================================

@st.cache_resource(show_spinner=False)
def train_models(X_train, y_train, X_valid, y_valid, rf_params, xgb_params,
                  use_gridsearch, use_smote, data_version):
    """Standardisasi -> SMOTE (data latih) -> training RF & XGBoost."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)

    smote_before = {"Kelas 0": int((y_train == 0).sum()), "Kelas 1": int((y_train == 1).sum())}

    if use_smote:
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    else:
        X_train_res, y_train_res = X_train_scaled, y_train

    smote_after = {"Kelas 0": int((y_train_res == 0).sum()), "Kelas 1": int((y_train_res == 1).sum())}

    rf_grid_info, xgb_grid_info = None, None

    if use_gridsearch:
        rf_grid = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid=RF_PARAM_GRID, cv=3, scoring="f1", n_jobs=-1,
        )
        rf_grid.fit(X_train_res, y_train_res)
        rf_model = rf_grid.best_estimator_
        rf_best_params = rf_grid.best_params_
        rf_grid_info = {"best_params": rf_grid.best_params_, "best_cv_f1": rf_grid.best_score_}

        xgb_grid = GridSearchCV(
            XGBClassifier(random_state=42, eval_metric="logloss"),
            param_grid=XGB_PARAM_GRID, cv=3, scoring="f1", n_jobs=-1,
        )
        xgb_grid.fit(X_train_res, y_train_res)
        xgb_model = xgb_grid.best_estimator_
        xgb_best_params = xgb_grid.best_params_
        xgb_grid_info = {"best_params": xgb_grid.best_params_, "best_cv_f1": xgb_grid.best_score_}
    else:
        rf_model = RandomForestClassifier(**rf_params, random_state=42)
        rf_model.fit(X_train_res, y_train_res)
        rf_best_params = rf_params

        xgb_model = XGBClassifier(**xgb_params, random_state=42, eval_metric="logloss")
        xgb_model.fit(X_train_res, y_train_res)
        xgb_best_params = xgb_params

    return {
        "scaler": scaler,
        "rf_model": rf_model,
        "xgb_model": xgb_model,
        "rf_best_params": rf_best_params,
        "xgb_best_params": xgb_best_params,
        "rf_grid_info": rf_grid_info,
        "xgb_grid_info": xgb_grid_info,
        "smote_before": smote_before,
        "smote_after": smote_after,
        "X_valid_scaled": X_valid_scaled,
    }


def evaluate_model(model, X_scaled, y_true):
    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:, 1]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob) if y_true.nunique() > 1 else np.nan,
        "cm": confusion_matrix(y_true, y_pred),
        "y_pred": y_pred,
        "y_prob": y_prob,
        "report": classification_report(y_true, y_pred, target_names=["Aman (0)", "Waspada (1)"], zero_division=0),
    }


def plot_confusion_matrix(cm, title, cmap="Blues"):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap,
                xticklabels=["Aman", "Waspada"], yticklabels=["Aman", "Waspada"],
                ax=ax, annot_kws={"size": 14, "weight": "bold"}, cbar=False)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    plt.tight_layout()
    return fig


def metrics_table(results, name):
    return pd.DataFrame({
        "Metrik": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"],
        name: [results["accuracy"], results["precision"], results["recall"],
               results["f1"], results["auc"]],
    })


# ============================================================
# 4. EVALUATION - SHAP EXPLAINABILITY
# ============================================================

@st.cache_resource(show_spinner=False)
def compute_shap(_xgb_model, X_test_scaled, feature_names, data_version, sample_size=100):
    explainer = shap.TreeExplainer(_xgb_model)
    X_shap = X_test_scaled[: min(sample_size, len(X_test_scaled))]
    shap_values = explainer.shap_values(X_shap)
    shap_df = pd.DataFrame({
        "Fitur": feature_names,
        "Mean_SHAP": np.abs(shap_values).mean(axis=0),
    }).sort_values("Mean_SHAP", ascending=False)
    return shap_values, X_shap, shap_df


# ============================================================
# FUNGSI BANTU TAMPILAN
# ============================================================

def kpi_card(col, label, value, delta=None, help_text=None):
    col.metric(label, value, delta=delta, help=help_text)


def df_to_excel_bytes(df: pd.DataFrame, sheet_name="Sheet1") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return buf.getvalue()


def model_to_bytes(obj) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getvalue()


# ============================================================
# SIDEBAR: UPLOAD DATA & PENGATURAN
# ============================================================

st.sidebar.markdown("## PLN UP3 Padang")
st.sidebar.caption("Sistem Prediksi Gangguan Distribusi Listrik — Random Forest & XGBoost")
st.sidebar.divider()

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")

uploaded_file = st.sidebar.file_uploader(
    "Unggah Data Mentah (.xlsx) — opsional",
    type=["xlsx", "xls"],
    help="Jika tidak diunggah, aplikasi otomatis mencari file Excel di folder data/ pada direktori yang sama dengan app.py.",
)

file_bytes = None
file_label = None

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_label = uploaded_file.name
else:
    local_files = sorted(
        glob.glob(os.path.join(DATA_DIR, "*.xlsx")) + glob.glob(os.path.join(DATA_DIR, "*.xls"))
    )
    if local_files:
        if len(local_files) == 1:
            chosen_path = local_files[0]
        else:
            chosen_name = st.sidebar.selectbox(
                "Pilih file data lokal (folder data/)",
                [os.path.basename(p) for p in local_files],
            )
            chosen_path = os.path.join(DATA_DIR, chosen_name)
        try:
            with open(chosen_path, "rb") as f:
                file_bytes = f.read()
            file_label = os.path.basename(chosen_path)
            st.sidebar.success(f"📂 Menggunakan data lokal: **{file_label}**")
        except Exception as e:
            st.sidebar.error(f"Gagal membaca file lokal {chosen_path}: {e}")

sheet_name = None
up_filter = "PDG"

if file_bytes is not None:
    try:
        sheets = get_sheet_names(file_bytes)
    except Exception as e:
        st.sidebar.error(f"Gagal membaca file: {e}")
        sheets = []
    if sheets:
        default_idx = sheets.index("Data Mentah APD") if "Data Mentah APD" in sheets else 0
        sheet_name = st.sidebar.selectbox("Pilih Sheet", sheets, index=default_idx)

    if sheet_name:
        try:
            raw_preview = load_raw_excel(file_bytes, sheet_name)
            up_options = ["(Semua)"] + sorted(raw_preview["UP"].dropna().unique().tolist()) \
                if "UP" in raw_preview.columns else ["(Semua)"]
            default_up = up_options.index("PDG") if "PDG" in up_options else 0
            up_filter = st.sidebar.selectbox("Filter Unit Pelayanan (UP)", up_options, index=default_up)
        except Exception as e:
            st.sidebar.error(f"Gagal memuat sheet: {e}")

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Pengaturan Model")
use_smote = st.sidebar.checkbox("Gunakan SMOTE (penyeimbangan kelas)", value=True)
use_gridsearch = st.sidebar.checkbox(
    "Aktifkan Hyperparameter Tuning (GridSearchCV)", value=False,
    help="Menjalankan pencarian grid seperti pada notebook penelitian. Proses ini bisa memakan waktu beberapa menit tergantung ukuran data.",
)

with st.sidebar.expander("Hyperparameter Manual (jika tuning nonaktif)"):
    rf_n_estimators = st.number_input("RF: n_estimators", 50, 500, DEFAULT_RF_PARAMS["n_estimators"], step=50)
    rf_max_depth = st.number_input("RF: max_depth", 3, 30, DEFAULT_RF_PARAMS["max_depth"])
    xgb_n_estimators = st.number_input("XGB: n_estimators", 50, 1000, DEFAULT_XGB_PARAMS["n_estimators"], step=50)
    xgb_lr = st.number_input("XGB: learning_rate", 0.001, 0.5, DEFAULT_XGB_PARAMS["learning_rate"], step=0.01, format="%.3f")
    xgb_max_depth = st.number_input("XGB: max_depth", 2, 15, DEFAULT_XGB_PARAMS["max_depth"])

rf_params = dict(n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                  min_samples_split=DEFAULT_RF_PARAMS["min_samples_split"],
                  min_samples_leaf=DEFAULT_RF_PARAMS["min_samples_leaf"])
xgb_params = dict(n_estimators=xgb_n_estimators, learning_rate=xgb_lr, max_depth=xgb_max_depth,
                   subsample=DEFAULT_XGB_PARAMS["subsample"],
                   colsample_bytree=DEFAULT_XGB_PARAMS["colsample_bytree"])

st.sidebar.divider()
PAGES = [
    " Dashboard",
    " Data Understanding",
    " Data Preparation",
    " Random Forest",
    " XGBoost",
    " Perbandingan Model",
    " Prediksi Penyulang",
    " Feature Importance",
    " SHAP Explainability",
    " Export Hasil",
]
page = st.sidebar.radio("Navigasi Halaman", PAGES, label_visibility="collapsed")


# ============================================================
# HEADER UTAMA
# ============================================================

st.markdown(
    f"""
    <div style="padding:1rem 1.5rem;background:linear-gradient(90deg,{PRIMARY_COLOR},#1B75BC);
    border-radius:12px;margin-bottom:1rem;">
    <h2 style="color:white;margin:0;"> Prediksi Gangguan Distribusi Listrik</h2>
    <p style="color:#DCEAF7;margin:0;">PT PLN (Persero) UP3 Padang &nbsp;|&nbsp; Random Forest & XGBoost &nbsp;|&nbsp; Metodologi CRISP-DM</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if file_bytes is None:
    st.info(
        "👋 Selamat datang! Silakan unggah file data mentah gangguan penyulang (.xlsx) melalui "
        "panel di sebelah kiri, atau letakkan file Excel di dalam folder **data/** pada direktori "
        "yang sama dengan app.py agar terdeteksi otomatis.\n\n"
        "**Struktur data yang dibutuhkan** mengikuti sheet *Data Mentah APD* pada file "
        "*MONEV GANGGUAN PENYULANG*, dengan kolom antara lain: `Tanggal`, `STATUS`, `UP`, `ULP`, "
        "`NAMA SUMBER`, `NAMA PENYULANG`, `JAM TRIP`, `BEBAN PADAM (A)`, `JAM MASUK`, `BEBAN MASUK (A)`, "
        "`LAMA PADAM`, `ENS`, `TIPE PADAM`, `INDIKASI`, `PENYEBAB GANGGUAN`, dan `KETERANGAN`."
    )
    st.markdown("### Alur Sistem (mengikuti tahapan CRISP-DM pada proposal penelitian)")
    st.markdown(
        """
        1. **Data Understanding** – memeriksa struktur, kualitas, dan karakteristik data mentah.
        2. **Data Preparation** – pembersihan, transformasi, agregasi bulanan per penyulang, fitur lag/rolling, dan pembentukan label target (P75).
        3. **Modeling** – standardisasi, SMOTE, serta pelatihan Random Forest dan XGBoost.
        4. **Evaluation** – metrik Accuracy/Precision/Recall/F1/ROC-AUC, Confusion Matrix, Feature Importance, dan SHAP Explainability.
        5. **Deployment** – prediksi status penyulang (Aman/Waspada) dan ekspor hasil melalui aplikasi ini.
        """
    )
    st.stop()

# ============================================================
# JALANKAN PIPELINE (DATA UNDERSTANDING -> DATA PREPARATION)
# ============================================================
try:
    with st.spinner("Memproses data (cleaning, feature engineering, agregasi)..."):
        pipe = run_full_pipeline(file_bytes, sheet_name, up_filter)
except Exception as e:
    st.error(f"Terjadi kesalahan saat memproses data: {e}")
    st.stop()

if len(pipe["X_train"]) < 10 or pipe["y_train"].nunique() < 2:
    st.warning(
        "Data hasil pemrosesan terlalu sedikit atau kelas target tidak seimbang penuh (hanya 1 kelas) "
        "untuk melatih model dengan andal. Periksa kembali cakupan data / filter UP yang dipilih."
    )

data_version = f"{file_label}-{up_filter}-{sheet_name}-{pipe['X'].shape}"

# ============================================================
# JALANKAN MODELING (dilewati jika data belum memadai)
# ============================================================
models = None
if len(pipe["X_train"]) >= 10 and pipe["y_train"].nunique() == 2:
    try:
        with st.spinner("Melatih model Random Forest & XGBoost..."):
            models = train_models(
                pipe["X_train"], pipe["y_train"], pipe["X_valid"], pipe["y_valid"],
                rf_params, xgb_params, use_gridsearch, use_smote, data_version,
            )
    except Exception as e:
        st.error(f"Terjadi kesalahan saat melatih model: {e}")

if models is not None:
    X_test_scaled = models["scaler"].transform(pipe["X_test"])
    rf_test_results = evaluate_model(models["rf_model"], X_test_scaled, pipe["y_test"])
    xgb_test_results = evaluate_model(models["xgb_model"], X_test_scaled, pipe["y_test"])
    rf_valid_results = evaluate_model(models["rf_model"], models["X_valid_scaled"], pipe["y_valid"])
    xgb_valid_results = evaluate_model(models["xgb_model"], models["X_valid_scaled"], pipe["y_valid"])
    X_train_scaled_full = models["scaler"].transform(pipe["X_train"])
    rf_train_results = evaluate_model(models["rf_model"], X_train_scaled_full, pipe["y_train"])
    xgb_train_results = evaluate_model(models["xgb_model"], X_train_scaled_full, pipe["y_train"])

    best_name = "XGBoost" if xgb_test_results["f1"] >= rf_test_results["f1"] else "Random Forest"
    best_model = models["xgb_model"] if best_name == "XGBoost" else models["rf_model"]
    best_results = xgb_test_results if best_name == "XGBoost" else rf_test_results


# ============================================================
# HALAMAN: DASHBOARD
# ============================================================
if page == " Dashboard":
    dataset = pipe["dataset"]
    df_clean = pipe["df_clean"]

    c1, c2, c3, c4 = st.columns(4)
    kpi_card(c1, "Total Baris Data Mentah", f"{pipe['raw'].shape[0]:,}")
    kpi_card(c2, "Data Setelah Cleaning", f"{df_clean.shape[0]:,}")
    kpi_card(c3, "Jumlah Penyulang", f"{dataset['NAMA PENYULANG'].nunique():,}")
    kpi_card(c4, "Total Gangguan Tercatat", f"{int(dataset['JUMLAH_GANGGUAN'].sum()):,}")

    c5, c6, c7 = st.columns(3)
    proporsi_waspada = dataset["STATUS_TARGET"].mean() * 100
    kpi_card(c5, "Proporsi Kelas Waspada", f"{proporsi_waspada:.1f}%")
    if models is not None:
        kpi_card(c6, "Model Terbaik (F1 Test)", best_name, help_text="Dipilih berdasarkan F1-Score tertinggi pada data uji")
        kpi_card(c7, "Accuracy Model Terbaik", f"{best_results['accuracy']*100:.2f}%")
    else:
        kpi_card(c6, "Model Terbaik", "Belum tersedia")
        kpi_card(c7, "Accuracy", "-")

    st.divider()
    colA, colB = st.columns(2)
    with colA:
        st.markdown("#### Tren Jumlah Gangguan per Bulan")
        tren = dataset.groupby(["TAHUN", "BULAN"])["JUMLAH_GANGGUAN"].sum().reset_index()
        tren["Periode"] = tren["TAHUN"].astype(str) + "-" + tren["BULAN"].astype(str).str.zfill(2)
        st.bar_chart(tren.set_index("Periode")["JUMLAH_GANGGUAN"])
    with colB:
        st.markdown("#### Top 10 Penyulang - Jumlah Gangguan")
        top10 = dataset.groupby("NAMA PENYULANG")["JUMLAH_GANGGUAN"].sum().sort_values(ascending=False).head(10)
        st.bar_chart(top10)

    colC, colD = st.columns(2)
    with colC:
        st.markdown("#### Distribusi Status Target")
        target_counts = dataset["STATUS_TARGET"].value_counts().rename({0: "Aman", 1: "Waspada"})
        st.bar_chart(target_counts)
    with colD:
        st.markdown("#### Total ENS per Bulan")
        ens_tren = dataset.groupby(["TAHUN", "BULAN"])["TOTAL_ENS"].sum().reset_index()
        ens_tren["Periode"] = ens_tren["TAHUN"].astype(str) + "-" + ens_tren["BULAN"].astype(str).str.zfill(2)
        st.bar_chart(ens_tren.set_index("Periode")["TOTAL_ENS"])

    st.caption(
        f"Threshold P75 — Jumlah Gangguan: **{pipe['thr_gangguan']:.2f}**, "
        f"Total ENS: **{pipe['thr_ens']:.2f}**. Penyulang dikategorikan **Waspada** apabila jumlah "
        f"gangguan atau total ENS bulanan melampaui salah satu ambang batas tersebut."
    )


# ============================================================
# HALAMAN: DATA UNDERSTANDING
# ============================================================
if page == " Data Understanding":
    st.markdown("##  Data Understanding")
    st.caption("Tahap CRISP-DM untuk memahami struktur, kualitas, dan karakteristik data mentah sebelum diproses lebih lanjut.")

    raw = pipe["raw"]
    st.markdown("### Struktur Dataset Mentah")
    c1, c2 = st.columns(2)
    kpi_card(c1, "Jumlah Baris", f"{raw.shape[0]:,}")
    kpi_card(c2, "Jumlah Kolom", f"{raw.shape[1]}")

    st.markdown("#### Pratinjau Data (10 baris pertama)")
    st.dataframe(raw.head(10), use_container_width=True)

    st.markdown("#### Informasi Tipe Data & Nilai Kosong")
    info_df = pd.DataFrame({
        "Kolom": raw.columns,
        "Tipe Data": raw.dtypes.astype(str).values,
        "Non-Null Count": raw.notnull().sum().values,
        "Missing (%)": (raw.isnull().mean() * 100).round(2).values,
    })
    st.dataframe(info_df, use_container_width=True, hide_index=True)

    st.markdown("#### Data Setelah Difilter Unit Pelayanan (UP)")
    st.write(f"Filter UP: **{up_filter}** — jumlah baris: **{pipe['df_clean'].shape[0]:,}** (sebelum tahap cleaning penuh)")

    st.markdown("#### Statistik Deskriptif Variabel Numerik")
    numeric_cols = raw.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        st.dataframe(raw[numeric_cols].describe().T, use_container_width=True)


# ============================================================
# HALAMAN: DATA PREPARATION
# ============================================================
if page == " Data Preparation":
    st.markdown("##  Data Preparation")
    st.caption("Pembersihan data, transformasi, agregasi bulanan per penyulang, fitur lag/rolling, dan pembentukan label target.")

    tabs = st.tabs([
        "1️⃣ Cleaning", "2️⃣ Transformasi Temporal", "3️⃣ Agregasi Bulanan",
        "4️⃣ Fitur Lag & Rolling", "5️⃣ Label Target", "6️⃣ Dataset Final",
    ])

    with tabs[0]:
        st.markdown("#### Hasil Pembersihan Data")
        st.write(f"Jumlah baris setelah cleaning (tanggal valid, lama padam terkonversi): **{pipe['df_clean'].shape[0]:,}**")
        st.dataframe(pipe["df_clean"].head(10), use_container_width=True)
        missing = pipe["df_clean"].isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            st.markdown("**Kolom yang masih memiliki nilai kosong:**")
            st.dataframe(missing.rename("Jumlah Kosong"), use_container_width=True)
        else:
            st.success("Tidak ada data kosong pada kolom utama setelah proses cleaning.")

    with tabs[1]:
        st.markdown("#### Fitur Temporal Hasil Transformasi")
        kolom_temporal = ["Tanggal", "TAHUN", "BULAN", "QUARTER", "HARI", "HARI_DALAM_MINGGU", "MINGGU_KE"]
        st.dataframe(pipe["df_feat"][kolom_temporal].head(10), use_container_width=True)

    with tabs[2]:
        st.markdown("#### Hasil Agregasi Bulanan per Penyulang")
        st.write(f"Jumlah baris agregasi: **{pipe['monthly_raw'].shape[0]:,}**")
        st.dataframe(pipe["monthly_raw"].head(10), use_container_width=True)
        st.markdown("#### Dataset Setelah Digabung dengan Fitur STATUS / TIPE / PENYEBAB / INDIKASI")
        pre_lag_cols = [c for c in pipe["dataset"].columns if "_LAG" not in c and "_ROLLING" not in c and c != "STATUS_TARGET"]
        st.write(f"Total fitur setelah penggabungan: **{len(pre_lag_cols)}**")
        st.dataframe(pipe["dataset"][pre_lag_cols].head(10), use_container_width=True)

    with tabs[3]:
        st.markdown("#### Fitur Lag (1, 2, 3 bulan) dan Rolling Mean (3 bulan)")
        lag_cols = [c for c in pipe["dataset"].columns if "_LAG" in c or "_ROLLING" in c]
        st.dataframe(pipe["dataset"][["TAHUN", "BULAN", "NAMA PENYULANG"] + lag_cols].head(10), use_container_width=True)

    with tabs[4]:
        st.markdown("#### Pembentukan Label Target (Threshold Persentil 75 / P75)")
        c1, c2 = st.columns(2)
        kpi_card(c1, "Threshold Jumlah Gangguan (P75)", f"{pipe['thr_gangguan']:.2f}")
        kpi_card(c2, "Threshold Total ENS (P75)", f"{pipe['thr_ens']:.2f}")
        target_dist = pipe["dataset"]["STATUS_TARGET"].value_counts().rename({0: "Aman (0)", 1: "Waspada (1)"})
        st.bar_chart(target_dist)
        st.dataframe(target_dist.rename("Jumlah"), use_container_width=True)

    with tabs[5]:
        st.markdown(f"#### Dataset Final ({pipe['dataset'].shape[1]} kolom, {pipe['dataset'].shape[0]:,} baris)")
        st.dataframe(pipe["dataset"].head(20), use_container_width=True)
        st.markdown("#### Pembagian Data (Split Temporal 70% : 15% : 15%)")
        n = len(pipe["X"])
        split_df = pd.DataFrame({
            "Subset": ["Train", "Validation", "Test"],
            "Jumlah Data": [len(pipe["X_train"]), len(pipe["X_valid"]), len(pipe["X_test"])],
            "Proporsi": [
                f"{len(pipe['X_train'])/n:.1%}", f"{len(pipe['X_valid'])/n:.1%}", f"{len(pipe['X_test'])/n:.1%}",
            ],
        })
        st.dataframe(split_df, use_container_width=True, hide_index=True)
        if models is not None:
            st.markdown("#### Standardisasi & SMOTE (Data Latih)")
            smote_df = pd.DataFrame({
                "Kelas": ["Kelas 0 (Aman)", "Kelas 1 (Waspada)"],
                "Sebelum SMOTE": [models["smote_before"]["Kelas 0"], models["smote_before"]["Kelas 1"]],
                "Sesudah SMOTE" if use_smote else "Tanpa SMOTE": [
                    models["smote_after"]["Kelas 0"], models["smote_after"]["Kelas 1"]
                ],
            })
            st.dataframe(smote_df, use_container_width=True, hide_index=True)


# ============================================================
# HALAMAN: RANDOM FOREST
# ============================================================
if page == " Random Forest":
    st.markdown("##  Model Random Forest")
    if models is None:
        st.warning("Model belum dapat dilatih karena data hasil pemrosesan belum memadai.")
    else:
        st.markdown("#### Parameter Model")
        st.json(models["rf_best_params"])
        if models["rf_grid_info"]:
            st.caption(f"Best CV F1-Score (GridSearchCV): {models['rf_grid_info']['best_cv_f1']:.4f}")

        st.markdown("#### Evaluasi pada Data Latih, Validasi, dan Uji")
        comp = pd.DataFrame({
            "Metrik": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"],
            "Train": [rf_train_results["accuracy"], rf_train_results["precision"], rf_train_results["recall"],
                      rf_train_results["f1"], rf_train_results["auc"]],
            "Validasi": [rf_valid_results["accuracy"], rf_valid_results["precision"], rf_valid_results["recall"],
                         rf_valid_results["f1"], rf_valid_results["auc"]],
            "Test": [rf_test_results["accuracy"], rf_test_results["precision"], rf_test_results["recall"],
                     rf_test_results["f1"], rf_test_results["auc"]],
        })
        st.dataframe(comp.style.format({"Train": "{:.2%}", "Validasi": "{:.2%}", "Test": "{:.2%}"}),
                     use_container_width=True, hide_index=True)

        gap = rf_train_results["accuracy"] - rf_test_results["accuracy"]
        if gap < 0.05:
            st.success(f"Gap Train-Test: {gap*100:.2f}% (< 5%) → tidak terindikasi overfitting.")
        else:
            st.warning(f"Gap Train-Test: {gap*100:.2f}% (≥ 5%) → berpotensi overfitting.")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Confusion Matrix (Data Uji)")
            st.pyplot(plot_confusion_matrix(rf_test_results["cm"], "Random Forest - Test", cmap="Blues"))
        with c2:
            st.markdown("#### Classification Report (Data Uji)")
            st.code(rf_test_results["report"])


# ============================================================
# HALAMAN: XGBOOST
# ============================================================
if page == " XGBoost":
    st.markdown("##  Model XGBoost")
    if models is None:
        st.warning("Model belum dapat dilatih karena data hasil pemrosesan belum memadai.")
    else:
        st.markdown("#### Parameter Model")
        st.json(models["xgb_best_params"])
        if models["xgb_grid_info"]:
            st.caption(f"Best CV F1-Score (GridSearchCV): {models['xgb_grid_info']['best_cv_f1']:.4f}")

        st.markdown("#### Evaluasi pada Data Latih, Validasi, dan Uji")
        comp = pd.DataFrame({
            "Metrik": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"],
            "Train": [xgb_train_results["accuracy"], xgb_train_results["precision"], xgb_train_results["recall"],
                      xgb_train_results["f1"], xgb_train_results["auc"]],
            "Validasi": [xgb_valid_results["accuracy"], xgb_valid_results["precision"], xgb_valid_results["recall"],
                         xgb_valid_results["f1"], xgb_valid_results["auc"]],
            "Test": [xgb_test_results["accuracy"], xgb_test_results["precision"], xgb_test_results["recall"],
                     xgb_test_results["f1"], xgb_test_results["auc"]],
        })
        st.dataframe(comp.style.format({"Train": "{:.2%}", "Validasi": "{:.2%}", "Test": "{:.2%}"}),
                     use_container_width=True, hide_index=True)

        gap = xgb_train_results["accuracy"] - xgb_test_results["accuracy"]
        if gap < 0.05:
            st.success(f"Gap Train-Test: {gap*100:.2f}% (< 5%) → tidak terindikasi overfitting.")
        else:
            st.warning(f"Gap Train-Test: {gap*100:.2f}% (≥ 5%) → berpotensi overfitting.")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Confusion Matrix (Data Uji)")
            st.pyplot(plot_confusion_matrix(xgb_test_results["cm"], "XGBoost - Test", cmap="Reds"))
        with c2:
            st.markdown("#### Classification Report (Data Uji)")
            st.code(xgb_test_results["report"])


# ============================================================
# HALAMAN: PERBANDINGAN MODEL
# ============================================================
if page == " Perbandingan Model":
    st.markdown("##  Perbandingan Performa Model")
    if models is None:
        st.warning("Model belum dapat dilatih karena data hasil pemrosesan belum memadai.")
    else:
        comparison_df = pd.DataFrame({
            "Metrik": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"],
            "Random Forest": [rf_test_results["accuracy"], rf_test_results["precision"], rf_test_results["recall"],
                               rf_test_results["f1"], rf_test_results["auc"]],
            "XGBoost": [xgb_test_results["accuracy"], xgb_test_results["precision"], xgb_test_results["recall"],
                        xgb_test_results["f1"], xgb_test_results["auc"]],
        })
        comparison_df["Selisih (XGB - RF)"] = comparison_df["XGBoost"] - comparison_df["Random Forest"]

        st.dataframe(
            comparison_df.style.format({"Random Forest": "{:.2%}", "XGBoost": "{:.2%}", "Selisih (XGB - RF)": "{:+.2%}"}),
            use_container_width=True, hide_index=True,
        )

        chart_df = comparison_df.set_index("Metrik")[["Random Forest", "XGBoost"]]
        st.bar_chart(chart_df)

        st.success(
            f"**Model Terbaik: {best_name}** — dipilih berdasarkan F1-Score tertinggi pada data uji "
            f"({best_results['f1']*100:.2f}%). Model ini digunakan pada halaman Prediksi, Feature Importance, "
            f"dan SHAP Explainability."
        )

        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(plot_confusion_matrix(rf_test_results["cm"], "Random Forest - Test", cmap="Blues"))
        with c2:
            st.pyplot(plot_confusion_matrix(xgb_test_results["cm"], "XGBoost - Test", cmap="Reds"))


# ============================================================
# HALAMAN: PREDIKSI PENYULANG
# ============================================================
if page == " Prediksi Penyulang":
    st.markdown("##  Prediksi Status Penyulang")
    st.caption("Menggunakan model terbaik untuk memprediksi status Aman / Waspada Gangguan pada suatu penyulang.")

    if models is None:
        st.warning("Model belum dapat dilatih karena data hasil pemrosesan belum memadai.")
    else:
        mode = st.radio("Mode Prediksi", ["Pilih dari Data Historis", "Input Manual Fitur"], horizontal=True)
        le = pipe["label_encoder"]
        X = pipe["X"]

        if mode == "Pilih dari Data Historis":
            dataset = pipe["dataset"]
            nama_list = sorted(dataset["NAMA PENYULANG"].unique().tolist())
            colf1, colf2 = st.columns(2)
            nama_pilih = colf1.selectbox("Pilih Penyulang", nama_list)
            sub = dataset[dataset["NAMA PENYULANG"] == nama_pilih].sort_values(["TAHUN", "BULAN"])
            periode_list = [f"{int(r.TAHUN)}-{int(r.BULAN):02d}" for r in sub.itertuples()]
            periode_pilih = colf2.selectbox("Pilih Periode (Tahun-Bulan)", periode_list, index=len(periode_list) - 1)
            thn, bln = periode_pilih.split("-")
            row = sub[(sub["TAHUN"] == int(thn)) & (sub["BULAN"] == int(bln))].iloc[0]

            fitur_row = X[(X["TAHUN"] == int(thn)) & (X["BULAN"] == int(bln)) &
                          (X["NAMA_PENYULANG_ENCODED"] == le.transform([nama_pilih])[0])]
            if fitur_row.empty:
                st.error("Data fitur untuk kombinasi ini tidak ditemukan.")
            else:
                fitur_scaled = models["scaler"].transform(fitur_row)
                pred = best_model.predict(fitur_scaled)[0]
                prob = best_model.predict_proba(fitur_scaled)[0, 1]

                label_aktual = "Waspada" if row["STATUS_TARGET"] == 1 else "Aman"
                label_pred = "Waspada" if pred == 1 else "Aman"

                c1, c2, c3 = st.columns(3)
                kpi_card(c1, "Prediksi Model", f"⚠️ {label_pred}" if pred == 1 else f"✅ {label_pred}")
                kpi_card(c2, "Probabilitas Waspada", f"{prob:.2%}")
                kpi_card(c3, "Status Aktual (Historis)", label_aktual)

                if label_pred == label_aktual:
                    st.success("Prediksi sesuai dengan data historis.")
                else:
                    st.warning("Prediksi berbeda dengan data historis (kemungkinan false positive/negative).")

                with st.expander("Lihat vektor fitur yang digunakan"):
                    st.dataframe(fitur_row.T.rename(columns={fitur_row.index[0]: "Nilai"}), use_container_width=True)

        else:
            st.markdown("Isi nilai fitur secara manual. Nilai default diambil dari **median** data historis.")
            defaults = X.median(numeric_only=True)
            groups = {
                "Identitas & Waktu": [c for c in X.columns if c in
                                      ["TAHUN", "BULAN", "QUARTER", "HARI", "HARI_DALAM_MINGGU", "MINGGU_KE", "NAMA_PENYULANG_ENCODED"]],
                "Status": [c for c in X.columns if c.startswith("STATUS_")],
                "Tipe Padam": [c for c in X.columns if c.startswith("TIPE_")],
                "Penyebab Gangguan": [c for c in X.columns if c.startswith("PENYEBAB_")],
                "Indikasi": [c for c in X.columns if c.startswith("INDIKASI_")],
                "Beban": [c for c in X.columns if "BEBAN" in c],
                "Fitur Lag & Rolling": [c for c in X.columns if "_LAG" in c or "_ROLLING" in c],
            }
            used_cols = sum(groups.values(), [])
            groups["Lainnya"] = [c for c in X.columns if c not in used_cols]

            input_values = {}
            with st.form("manual_predict_form"):
                for group_name, cols in groups.items():
                    if not cols:
                        continue
                    with st.expander(group_name, expanded=(group_name == "Identitas & Waktu")):
                        ncol = 3
                        cols_ui = st.columns(ncol)
                        for i, col in enumerate(cols):
                            default_val = float(defaults.get(col, 0.0))
                            input_values[col] = cols_ui[i % ncol].number_input(
                                col, value=default_val, key=f"manual_{col}"
                            )
                submitted = st.form_submit_button("Prediksi")

            if submitted:
                input_df = pd.DataFrame([input_values])[X.columns]
                input_scaled = models["scaler"].transform(input_df)
                pred = best_model.predict(input_scaled)[0]
                prob = best_model.predict_proba(input_scaled)[0, 1]
                label_pred = "Waspada" if pred == 1 else "Aman"
                c1, c2 = st.columns(2)
                kpi_card(c1, "Prediksi Model", f"⚠️ {label_pred}" if pred == 1 else f"✅ {label_pred}")
                kpi_card(c2, "Probabilitas Waspada", f"{prob:.2%}")


# ============================================================
# HALAMAN: FEATURE IMPORTANCE
# ============================================================
if page == " Feature Importance":
    st.markdown("##  Feature Importance (XGBoost)")
    if models is None:
        st.warning("Model belum dapat dilatih karena data hasil pemrosesan belum memadai.")
    else:
        importance_df = pd.DataFrame({
            "Fitur": pipe["X"].columns,
            "Importance": models["xgb_model"].feature_importances_,
        }).sort_values("Importance", ascending=False)

        top_n = st.slider("Jumlah fitur teratas ditampilkan", 5, min(40, len(importance_df)), 20)
        top_features = importance_df.head(top_n)

        fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.32)))
        colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(top_features)))[::-1]
        ax.barh(top_features["Fitur"], top_features["Importance"], color=colors)
        ax.invert_yaxis()
        ax.set_xlabel("Nilai Importance")
        ax.set_title(f"Top {top_n} Feature Importance - XGBoost")
        plt.tight_layout()
        st.pyplot(fig)

        st.dataframe(importance_df, use_container_width=True, hide_index=True)


# ============================================================
# HALAMAN: SHAP EXPLAINABILITY
# ============================================================
if page == " SHAP Explainability":
    st.markdown("##  SHAP Explainability (XGBoost)")
    st.caption("Menjelaskan arah dan besarnya kontribusi setiap variabel terhadap hasil prediksi model.")

    if models is None:
        st.warning("Model belum dapat dilatih karena data hasil pemrosesan belum memadai.")
    elif len(pipe["X_test"]) < 5:
        st.warning("Data uji terlalu sedikit untuk menghitung SHAP secara representatif.")
    else:
        with st.spinner("Menghitung nilai SHAP..."):
            shap_values, X_shap, shap_df = compute_shap(
                models["xgb_model"], X_test_scaled, pipe["X"].columns.tolist(), data_version,
            )

        st.markdown("#### SHAP Summary Plot")
        fig1 = plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_shap, feature_names=pipe["X"].columns.tolist(), max_display=20, show=False)
        st.pyplot(fig1)
        plt.close(fig1)

        st.markdown("#### SHAP Bar Plot (Top 20)")
        top20 = shap_df.head(20)
        fig2, ax2 = plt.subplots(figsize=(9, 8))
        ax2.barh(top20["Fitur"], top20["Mean_SHAP"])
        ax2.invert_yaxis()
        ax2.set_xlabel("Mean |SHAP Value|")
        ax2.set_title("Top 20 SHAP Feature Importance")
        plt.tight_layout()
        st.pyplot(fig2)

        st.markdown("#### Tabel Top 10 SHAP Feature Importance")
        st.dataframe(shap_df.head(10), use_container_width=True, hide_index=True)


# ============================================================
# HALAMAN: EXPORT HASIL
# ============================================================
if page == " Export Hasil":
    st.markdown("##  Export Hasil")
    if models is None:
        st.warning("Model belum dapat dilatih karena data hasil pemrosesan belum memadai.")
    else:
        le = pipe["label_encoder"]
        y_pred_final = best_model.predict(X_test_scaled)
        y_prob_final = best_model.predict_proba(X_test_scaled)[:, 1]

        prediction_df = pd.DataFrame({
            "TAHUN": pipe["X_test"]["TAHUN"].values,
            "BULAN": pipe["X_test"]["BULAN"].values,
            "NAMA_PENYULANG": le.inverse_transform(pipe["X_test"]["NAMA_PENYULANG_ENCODED"].values),
            "AKTUAL": ["Waspada" if v == 1 else "Aman" for v in pipe["y_test"].values],
            "PREDIKSI": ["Waspada" if p == 1 else "Aman" for p in y_pred_final],
            "PROBABILITAS_WASPADA": y_prob_final,
        })

        comparison_df = pd.DataFrame({
            "Metrik": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"],
            "Random Forest": [rf_test_results["accuracy"], rf_test_results["precision"], rf_test_results["recall"],
                               rf_test_results["f1"], rf_test_results["auc"]],
            "XGBoost": [xgb_test_results["accuracy"], xgb_test_results["precision"], xgb_test_results["recall"],
                        xgb_test_results["f1"], xgb_test_results["auc"]],
        })

        importance_df = pd.DataFrame({
            "Fitur": pipe["X"].columns,
            "Importance": models["xgb_model"].feature_importances_,
        }).sort_values("Importance", ascending=False)

        st.markdown("#### Pratinjau Hasil Prediksi (Data Uji)")
        st.dataframe(prediction_df, use_container_width=True, hide_index=True)

        c1, c2, c3 = st.columns(3)
        c1.download_button("⬇️ Unduh Hasil Prediksi (CSV)", prediction_df.to_csv(index=False).encode("utf-8"),
                            "hasil_prediksi.csv", "text/csv")
        c1.download_button("⬇️ Unduh Hasil Prediksi (Excel)", df_to_excel_bytes(prediction_df, "Prediksi"),
                            "hasil_prediksi.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        c2.download_button("⬇️ Unduh Perbandingan Model (CSV)", comparison_df.to_csv(index=False).encode("utf-8"),
                            "model_results.csv", "text/csv")
        c2.download_button("⬇️ Unduh Feature Importance (CSV)", importance_df.to_csv(index=False).encode("utf-8"),
                            "feature_importance.csv", "text/csv")

        c3.download_button("⬇️ Unduh Model Terbaik (.pkl)", model_to_bytes(best_model),
                            f"best_model_{best_name.lower().replace(' ', '_')}.pkl", "application/octet-stream")
        c3.download_button("⬇️ Unduh Scaler (.pkl)", model_to_bytes(models["scaler"]),
                            "scaler.pkl", "application/octet-stream")
        c3.download_button("⬇️ Unduh Label Encoder (.pkl)", model_to_bytes(le),
                            "encoder_penyulang.pkl", "application/octet-stream")

        st.markdown("#### Dataset Hasil Olahan Lengkap")
        st.download_button("⬇️ Unduh Dataset Final (CSV)", pipe["dataset"].to_csv(index=False).encode("utf-8"),
                            "dataset_final.csv", "text/csv")