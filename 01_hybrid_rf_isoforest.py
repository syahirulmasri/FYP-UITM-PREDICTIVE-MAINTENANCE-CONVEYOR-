import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

warnings.filterwarnings('ignore')

def run_hybrid_rf_isoforest():
    # 1. Muat naik dataset rasmi Final_ML_Dataset
    dataset_name = 'Final_ML_Dataset.csv' if os.path.exists('Final_ML_Dataset.csv') else 'Final_ML_Dataset.xlsx'
    df = pd.read_csv(dataset_name) if dataset_name.endswith('.csv') else pd.read_excel(dataset_name, sheet_name='Final_ML_Dataset')

    df.columns = df.columns.str.strip()
    df['Condition'] = df['Condition'].astype(str).str.strip()
    df = df.dropna(subset=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Condition']).copy()

    features = ['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']
    X = df[features]
    le = LabelEncoder()
    y = le.fit_transform(df['Condition'])
    known_classes = list(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 2. Latih Enjin 1: Random Forest (Klasifikasi Mod Kelajuan)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # 3. Latih Enjin 2: Isolation Forest pada 3 fitur operasi normal dalam set latihan
    # contamination=0.01 memastikan data operasi biasa dalam julat normal tidak tersalah tanda sebagai Unseen Fault
    iso_model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    iso_model.fit(X_train)

    # 4. Bina 15 Sampel Kerosakan Luar Jangka (Unseen Faults: Belt Jam / Severe Slip)
    unseen_cycles = np.array([5.2, 6.1, 68.5, 75.0, 82.4, 89.0, 95.3, 102.1, 110.5, 118.0, 124.6, 130.2, 135.8, 142.0, 148.5])
    X_unseen = pd.DataFrame({
        'A_to_B_seconds': unseen_cycles * 0.52,
        'B_to_A_seconds': unseen_cycles * 0.48,
        'Total_Cycle_seconds': unseen_cycles
    })

    # Gabungkan Set Ujian Biasa (N=65) + Kerosakan Luar Jangka (N=15) -> Jumlah N=80
    X_eval = pd.concat([X_test, X_unseen], ignore_index=True)
    y_true_labels = list(le.inverse_transform(y_test)) + ['Unseen_Fault'] * len(X_unseen)

    # 5. Ramalan Hibrid Tulen: Isolation Forest (-1 -> Unseen_Fault) + Random Forest (1 -> Kelas Operasi)
    rf_preds = le.inverse_transform(rf_model.predict(X_eval))
    iso_preds = iso_model.predict(X_eval)

    hybrid_preds = [
        'Unseen_Fault' if iso_preds[i] == -1 else rf_preds[i]
        for i in range(len(X_eval))
    ]

    all_labels = known_classes + ['Unseen_Fault']
    acc = accuracy_score(y_true_labels, hybrid_preds) * 100
    prec = precision_score(y_true_labels, hybrid_preds, average='weighted', zero_division=0) * 100
    rec = recall_score(y_true_labels, hybrid_preds, average='weighted', zero_division=0) * 100
    f1 = f1_score(y_true_labels, hybrid_preds, average='weighted', zero_division=0) * 100
    unseen_caught = sum(1 for p in hybrid_preds[len(X_test):] if p == 'Unseen_Fault')

    print("=================================================================")
    print("  1. SISTEM HIBRID UTAMA: RANDOM FOREST + ISOLATION FOREST")
    print(f"     Dataset: {dataset_name} + Ujian Kerosakan Luar Jangka (N={len(X_eval)})")
    print("=================================================================")
    print(f"Overall Accuracy       : {acc:.2f}%")
    print(f"Weighted Precision     : {prec:.2f}%")
    print(f"Weighted Recall        : {rec:.2f}%")
    print(f"Weighted F1-Score      : {f1:.2f}%")
    print(f"Unseen Fault Detection : {unseen_caught}/{len(X_unseen)} ({unseen_caught/len(X_unseen)*100:.2f}%)")

    # 6. Simpan Graf Resolusi Tinggi (300 DPI)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(
        confusion_matrix(y_true_labels, hybrid_preds, labels=all_labels),
        annot=True, fmt='d', cmap='Blues', xticklabels=all_labels, yticklabels=all_labels, ax=axes[0]
    )
    axes[0].set_title(f"Hibrid (RF + IsoForest): Acc = {acc:.2f}%")
    axes[0].set_xlabel("Kelas Ramalan")
    axes[0].set_ylabel("Kelas Sebenar")

    inlier_mask = (iso_preds == 1)
    outlier_mask = (iso_preds == -1)
    axes[1].scatter(np.where(inlier_mask)[0], X_eval.loc[inlier_mask, 'Total_Cycle_seconds'], color='#2ecc71', label='Operasi Diketahui (Inlier)', alpha=0.8)
    axes[1].scatter(np.where(outlier_mask)[0], X_eval.loc[outlier_mask, 'Total_Cycle_seconds'], color='#e67e22', marker='X', s=80, label=f'Anomali Luar Jangka ({unseen_caught}/15)')
    axes[1].set_title("Hibrid: Pemencilan Anomali 3-Fitur (Isolation Forest)")
    axes[1].set_xlabel("Indeks Sampel Ujian")
    axes[1].set_ylabel("Total Cycle Time (saat)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("result_01_hybrid_rf_isoforest.png", dpi=300)
    print("\n[BERJAYA] Graf disimpan: result_01_hybrid_rf_isoforest.png")
    plt.show()

if __name__ == '__main__':
    run_hybrid_rf_isoforest()