import os
import warnings
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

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
    class_names = list(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    dt_standalone = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt_standalone.fit(X_train, y_train)
    y_pred = dt_standalone.predict(X_test)

    print("=================================================================")
    print("  3. STANDALONE BASELINE 2: DECISION TREE SAHAJA")
    print(f"     Dataset: {dataset_name} (N={len(df)})")
    print("=================================================================")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred)*100:.2f}%")
    print(f"Precision : {precision_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
    print(f"Recall    : {recall_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
    print(f"F1-Score  : {f1_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
    print("\nLaporan Klasifikasi Terperinci:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    plt.figure(figsize=(6, 4.8))
    sns.heatmap(
        confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Oranges',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title("Standalone Decision Tree: Confusion Matrix")
    plt.xlabel("Kelas Ramalan")
    plt.ylabel("Kelas Sebenar")
    plt.tight_layout()
    plt.savefig("result_03_standalone_dt.png", dpi=300)
    print("[BERJAYA] Graf disimpan: result_03_standalone_dt.png")
    plt.show()

if __name__ == '__main__':
    run_standalone_dt()