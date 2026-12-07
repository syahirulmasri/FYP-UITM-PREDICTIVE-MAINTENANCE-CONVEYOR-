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
    # 1. Muat naik dataset rasmi Final_ML_Dataset (.csv atau .xlsx)
    if os.path.exists('Final_ML_Dataset.csv'):
        dataset_name = 'Final_ML_Dataset.csv'
        df = pd.read_csv(dataset_name)
    elif os.path.exists('Final_ML_Dataset.xlsx'):
        dataset_name = 'Final_ML_Dataset.xlsx'
        df = pd.read_excel(dataset_name, sheet_name='Final_ML_Dataset')
    else:
        raise FileNotFoundError("Fail 'Final_ML_Dataset.csv' atau 'Final_ML_Dataset.xlsx' tidak ditemui.")

    df.columns = df.columns.str.strip()
    df['Condition'] = df['Condition'].astype(str).str.strip()
    df = df.dropna(subset=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Condition']).copy()

    X = df[['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']]
    le = LabelEncoder()
    y = le.fit_transform(df['Condition'])
    class_names = list(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 2. Enjin Klasifikasi: Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)

    # 3. Enjin Pengesan Anomali: Isolation Forest (Dilatih pada kelas Normal sahaja)
    df_healthy = df[df['Condition'] == 'Normal']
    iso_model = IsolationForest(contamination=0.05, random_state=42)
    iso_model.fit(df_healthy[['Total_Cycle_seconds']])
    df['Iso_Pred'] = iso_model.predict(df[['Total_Cycle_seconds']])

    print("=================================================================")
    print("  1. SISTEM HIBRID UTAMA: RANDOM FOREST + ISOLATION FOREST")
    print(f"     Dataset: {dataset_name} (N={len(df)})")
    print("=================================================================")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred)*100:.2f}%")
    print(f"Precision : {precision_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
    print(f"Recall    : {recall_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
    print(f"F1-Score  : {f1_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
    print("\nPecahan Pengesanan Anomali (Isolation Forest):")
    print(pd.crosstab(df['Condition'], np.where(df['Iso_Pred'] == 1, 'Normal (Inlier)', 'Anomali (Outlier)')))

    # 4. Simpan Graf Resolusi Tinggi (300 DPI)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    sns.heatmap(
        confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names, ax=axes[0]
    )
    axes[0].set_title("Hibrid: Confusion Matrix (Random Forest)")
    axes[0].set_xlabel("Kelas Ramalan")
    axes[0].set_ylabel("Kelas Sebenar")

    axes[1].hist(df[df['Iso_Pred'] == 1]['Total_Cycle_seconds'], bins=15, alpha=0.75, label='Normal (Inlier)', color='#2ecc71')
    axes[1].hist(df[df['Iso_Pred'] == -1]['Total_Cycle_seconds'], bins=15, alpha=0.75, label='Anomali (Outlier)', color='#e67e22')
    axes[1].set_title("Hibrid: Pemencilan Anomali (Isolation Forest)")
    axes[1].set_xlabel("Total Cycle Time (saat)")
    axes[1].set_ylabel("Kekerapan")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("result_01_hybrid_rf_isoforest.png", dpi=300)
    print("\n[BERJAYA] Graf disimpan: result_01_hybrid_rf_isoforest.png")
    plt.show()

if __name__ == '__main__':
    run_hybrid_rf_isoforest()