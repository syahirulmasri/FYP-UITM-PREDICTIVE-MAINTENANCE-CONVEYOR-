import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_squared_error, mean_absolute_error, r2_score
)

warnings.filterwarnings('ignore')

"""
==============================================================================
UNIFIED 4-MODEL MACHINE LEARNING BENCHMARK ON REAL LAB DATASET
Project : Data-Driven Predictive Maintenance of PLC-Based Conveyor System
Author  : Muhammad Syahirul Bin Masri (UiTM)
Dataset : Final_ML_Dataset (Timestamp_Start, A_to_B_seconds, B_to_A_seconds,
          Total_Cycle_seconds, Condition)
==============================================================================
"""

# ==============================================================================
# 1. FUNGSI MEMUAT NAIK DATASET SEBENAR (FINAL_ML_DATASET)
# ==============================================================================
def load_final_dataset(base_filename="Final_ML_Dataset"):
    # Kesan secara automatik sama ada fail disimpan dalam format .csv atau .xlsx
    if os.path.exists(f"{base_filename}.csv"):
        file_path = f"{base_filename}.csv"
        df = pd.read_csv(file_path)
    elif os.path.exists(f"{base_filename}.xlsx"):
        file_path = f"{base_filename}.xlsx"
        df = pd.read_excel(file_path, sheet_name="Final_ML_Dataset")
    else:
        raise FileNotFoundError(
            f"Fail '{base_filename}.csv' atau '{base_filename}.xlsx' tidak ditemui dalam folder semasa."
        )

    # Bersihkan ruang kosong (whitespace) pada nama lajur dan nilai teks
    df.columns = df.columns.str.strip()
    df['Condition'] = df['Condition'].astype(str).str.strip()

    # Buang baris kosong (NaN) jika ada
    df = df.dropna(subset=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Condition']).copy()

    print(f"[BERJAYA] Fail '{file_path}' berjaya dimuatkan! Jumlah rekod bersih: {len(df)} baris.")
    print("[INFO] Taburan Kelas dalam Kolum 'Condition':")
    print(df['Condition'].value_counts().to_string())
    print("-" * 73 + "\n")

    return df

# ==============================================================================
# 2. PENILAIAN & PERBANDINGAN 4 KAEDAH MACHINE LEARNING
# ==============================================================================
def run_unified_4models_evaluation():
    df = load_final_dataset("Final_ML_Dataset")

    # Ciri input (Features) dan sasaran (Target) daripada dataset sebenar
    X = df[['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']]
    y_raw = df['Condition']

    # Tukar label teks (cth: Normal, Warning, Anomaly_Low) kepada kod nombor
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    class_names = list(le.classes_)

    # Bahagikan 80% Latihan, 20% Ujian (mengikut metodologi Bab 3)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
    )

    # --------------------------------------------------------------------------
    # PASANGAN 1: RANDOM FOREST vs. DECISION TREE (SUPERVISED CLASSIFICATION)
    # --------------------------------------------------------------------------
    rf_cls = RandomForestClassifier(n_estimators=100, random_state=42)
    dt_cls = DecisionTreeClassifier(max_depth=4, random_state=42)

    rf_cls.fit(X_train, y_train)
    dt_cls.fit(X_train, y_train)

    y_pred_rf = rf_cls.predict(X_test)
    y_pred_dt = dt_cls.predict(X_test)

    cls_summary = pd.DataFrame({
        'Model': ['Random Forest Classifier', 'Decision Tree Classifier'],
        'Accuracy (%)': [
            round(accuracy_score(y_test, y_pred_rf) * 100, 2),
            round(accuracy_score(y_test, y_pred_dt) * 100, 2)
        ],
        'Precision (%)': [
            round(precision_score(y_test, y_pred_rf, average='weighted', zero_division=0) * 100, 2),
            round(precision_score(y_test, y_pred_dt, average='weighted', zero_division=0) * 100, 2)
        ],
        'Recall (%)': [
            round(recall_score(y_test, y_pred_rf, average='weighted', zero_division=0) * 100, 2),
            round(recall_score(y_test, y_pred_dt, average='weighted', zero_division=0) * 100, 2)
        ],
        'F1-Score (%)': [
            round(f1_score(y_test, y_pred_rf, average='weighted', zero_division=0) * 100, 2),
            round(f1_score(y_test, y_pred_dt, average='weighted', zero_division=0) * 100, 2)
        ]
    })

    print("=== PASANGAN 1: RANDOM FOREST vs. DECISION TREE (KLASIFIKASI KONDISI) ===")
    print(cls_summary.to_string(index=False))
    print("\n")

    # --------------------------------------------------------------------------
    # PASANGAN 2: RANDOM FOREST REGRESSOR vs. LINEAR REGRESSION (CYCLE TIME)
    # --------------------------------------------------------------------------
    # Meramal Total_Cycle_seconds berdasarkan A_to_B_seconds dan Condition_Code
    X_reg = pd.DataFrame({
        'A_to_B_seconds': df['A_to_B_seconds'],
        'Condition_Code': y_encoded
    })
    y_reg = df['Total_Cycle_seconds']

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.20, random_state=42
    )

    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    lr_reg = LinearRegression()

    rf_reg.fit(X_train_r, y_train_r)
    lr_reg.fit(X_train_r, y_train_r)

    y_pred_rf_r = rf_reg.predict(X_test_r)
    y_pred_lr_r = lr_reg.predict(X_test_r)

    reg_summary = pd.DataFrame({
        'Model': ['Random Forest Regressor', 'Linear Regression (Baseline)'],
        'RMSE (s)': [
            round(np.sqrt(mean_squared_error(y_test_r, y_pred_rf_r)), 4),
            round(np.sqrt(mean_squared_error(y_test_r, y_pred_lr_r)), 4)
        ],
        'MAE (s)': [
            round(mean_absolute_error(y_test_r, y_pred_rf_r), 4),
            round(mean_absolute_error(y_test_r, y_pred_lr_r), 4)
        ],
        'R2 Score': [
            round(r2_score(y_test_r, y_pred_rf_r), 4),
            round(r2_score(y_test_r, y_pred_lr_r), 4)
        ]
    })

    print("=== PASANGAN 2: RANDOM FOREST vs. LINEAR REGRESSION (RAMALAN KITARAN) ===")
    print(reg_summary.to_string(index=False))
    print("\n")

    # --------------------------------------------------------------------------
    # PASANGAN 3: ISOLATION FOREST (UNSUPERVISED ANOMALY DETECTION)
    # --------------------------------------------------------------------------
    # Kenal pasti kelas sihat ('Normal' / 'Medium') sebagai baseline latihan Isolation Forest
    normal_mask = df['Condition'].str.contains('Normal|Medium', case=False, regex=True)

    if normal_mask.sum() >= 10:
        df_healthy = df[normal_mask]
    else:
        # Sandaran jika nama label berbeza: ambil persentil tengah sebagai baseline sihat
        q_low, q_high = df['Total_Cycle_seconds'].quantile([0.25, 0.75])
        df_healthy = df[(df['Total_Cycle_seconds'] >= q_low) & (df['Total_Cycle_seconds'] <= q_high)]

    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    iso_forest.fit(df_healthy[['Total_Cycle_seconds']])

    # Ramal anomali pada keseluruhan dataset sebenar (1 = Normal, -1 = Anomali)
    df['Iso_Pred'] = iso_forest.predict(df[['Total_Cycle_seconds']])
    df['Iso_Label'] = np.where(df['Iso_Pred'] == 1, 'Normal (Inlier)', 'Anomali (Outlier)')

    # Bandingkan pengesanan anomali Isolation Forest merentas setiap kelas Condition
    iso_breakdown = pd.crosstab(df['Condition'], df['Iso_Label'])

    print("=== PASANGAN 3: ISOLATION FOREST ANOMALY DETECTION BREAKDOWN ===")
    print(iso_breakdown)
    print("\n")

    # ==========================================================================
    # 3. JANA RAJAH PERBANDINGAN 4 KAEDAH UNTUK BAB 4 TESIS (300 DPI PNG)
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    plt.suptitle(
        "Penilaian Prestasi 4 Kaedah Machine Learning pada Final_ML_Dataset",
        fontsize=14, fontweight='bold'
    )

    # Subplot 1: Confusion Matrix Random Forest
    cm_rf = confusion_matrix(y_test, y_pred_rf)
    sns.heatmap(
        cm_rf, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names, ax=axes[0]
    )
    axes[0].set_title("Pasangan 1: Confusion Matrix\n(Random Forest Classifier)")
    axes[0].set_xlabel("Kelas Ramalan")
    axes[0].set_ylabel("Kelas Sebenar")

    # Subplot 2: Perbandingan RMSE Random Forest vs Linear Regression
    models_reg = ['Random Forest\nRegressor', 'Linear\nRegression']
    rmse_vals = reg_summary['RMSE (s)'].values
    bars = axes[1].bar(models_reg, rmse_vals, color=['#2ecc71', '#e74c3c'], width=0.45)
    axes[1].set_title("Pasangan 2: Ralat Ramalan RMSE\n(Lebih Rendah = Lebih Tepat)")
    axes[1].set_ylabel("Root Mean Square Error (saat)")
    for bar in bars:
        yval = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0, yval,
            f"{yval:.4f}s", ha='center', va='bottom', fontweight='bold'
        )

    # Subplot 3: Taburan Isolation Forest pada Dataset Sebenar
    inliers = df[df['Iso_Pred'] == 1]['Total_Cycle_seconds']
    outliers = df[df['Iso_Pred'] == -1]['Total_Cycle_seconds']
    axes[2].hist(inliers, bins=15, alpha=0.75, label='Normal (Inlier)', color='#2ecc71')
    axes[2].hist(outliers, bins=15, alpha=0.75, label='Anomali / Degradasi (Outlier)', color='#e67e22')
    axes[2].set_title("Pasangan 3: Pengesanan Anomali\n(Isolation Forest pada Total Cycle)")
    axes[2].set_xlabel("Total Cycle Time (saat)")
    axes[2].set_ylabel("Kekerapan Sampel")
    axes[2].legend()

    plt.tight_layout()
    output_img = "chapter4_final_dataset_4models.png"
    plt.savefig(output_img, dpi=300)
    print(f"[BERJAYA] Graf perbandingan resolusi tinggi disimpan sebagai: {output_img}")
    plt.show()

if __name__ == '__main__':
    run_unified_4models_evaluation()
    