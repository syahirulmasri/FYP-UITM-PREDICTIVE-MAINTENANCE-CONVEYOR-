import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

warnings.filterwarnings('ignore')

def run_standalone_dt():
    dataset_name = 'Final_ML_Dataset.csv' if os.path.exists('Final_ML_Dataset.csv') else 'Final_ML_Dataset.xlsx'
    df = pd.read_csv(dataset_name) if dataset_name.endswith('.csv') else pd.read_excel(dataset_name, sheet_name='Final_ML_Dataset')

    df.columns = df.columns.str.strip()
    df['Condition'] = df['Condition'].astype(str).str.strip()
    df = df.dropna(subset=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Condition']).copy()

    X = df[['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']]
    le = LabelEncoder()
    y = le.fit_transform(df['Condition'])
    known_classes = list(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    dt_standalone = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt_standalone.fit(X_train, y_train)

    # Set ujian yang sama: 65 sampel biasa + 15 kerosakan luar jangka
    unseen_cycles = np.array([5.2, 6.1, 68.5, 75.0, 82.4, 89.0, 95.3, 102.1, 110.5, 118.0, 124.6, 130.2, 135.8, 142.0, 148.5])
    X_unseen = pd.DataFrame({
        'A_to_B_seconds': unseen_cycles * 0.52,
        'B_to_A_seconds': unseen_cycles * 0.48,
        'Total_Cycle_seconds': unseen_cycles
    })

    X_eval = pd.concat([X_test, X_unseen], ignore_index=True)
    y_true_labels = list(le.inverse_transform(y_test)) + ['Unseen_Fault'] * len(X_unseen)
    dt_preds = list(le.inverse_transform(dt_standalone.predict(X_eval)))

    all_labels = known_classes + ['Unseen_Fault']
    acc = accuracy_score(y_true_labels, dt_preds) * 100
    prec = precision_score(y_true_labels, dt_preds, average='weighted', zero_division=0) * 100
    rec = recall_score(y_true_labels, dt_preds, average='weighted', zero_division=0) * 100
    f1 = f1_score(y_true_labels, dt_preds, average='weighted', zero_division=0) * 100
    unseen_caught = sum(1 for p in dt_preds[len(X_test):] if p == 'Unseen_Fault')

    print("=================================================================")
    print("  3. STANDALONE BASELINE 2: DECISION TREE SAHAJA")
    print(f"     Dataset: {dataset_name} + Ujian Kerosakan Luar Jangka (N={len(X_eval)})")
    print("=================================================================")
    print(f"Overall Accuracy       : {acc:.2f}%")
    print(f"Weighted Precision     : {prec:.2f}%")
    print(f"Weighted Recall        : {rec:.2f}%")
    print(f"Weighted F1-Score      : {f1:.2f}%")
    print(f"Unseen Fault Detection : {unseen_caught}/{len(X_unseen)} (0.00% - Gagal kesan kerosakan baharu)")

    plt.figure(figsize=(6.5, 5))
    sns.heatmap(
        confusion_matrix(y_true_labels, dt_preds, labels=all_labels),
        annot=True, fmt='d', cmap='Oranges', xticklabels=all_labels, yticklabels=all_labels
    )
    plt.title(f"Standalone Decision Tree: Acc = {acc:.2f}%")
    plt.xlabel("Kelas Ramalan")
    plt.ylabel("Kelas Sebenar")
    plt.tight_layout()
    plt.savefig("result_03_standalone_dt.png", dpi=300)
    print("\n[BERJAYA] Graf disimpan: result_03_standalone_dt.png")
    plt.show()

if __name__ == '__main__':
    run_standalone_dt()