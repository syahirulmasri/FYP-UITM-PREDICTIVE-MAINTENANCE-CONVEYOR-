import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

def run_standalone_lr():
    dataset_name = 'Final_ML_Dataset.csv' if os.path.exists('Final_ML_Dataset.csv') else 'Final_ML_Dataset.xlsx'
    df = pd.read_csv(dataset_name) if dataset_name.endswith('.csv') else pd.read_excel(dataset_name, sheet_name='Final_ML_Dataset')

    df.columns = df.columns.str.strip()
    df['Condition'] = df['Condition'].astype(str).str.strip()
    df = df.dropna(subset=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Condition']).copy()

    le = LabelEncoder()
    df['Condition_Code'] = le.fit_transform(df['Condition'])

    X_reg = df[['A_to_B_seconds', 'Condition_Code']]
    y_reg = df['Total_Cycle_seconds']

    X_train, X_test, y_train, y_test = train_test_split(
        X_reg, y_reg, test_size=0.20, random_state=42
    )

    lr_standalone = LinearRegression()
    lr_standalone.fit(X_train, y_train)
    y_pred = lr_standalone.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("=================================================================")
    print("  4. STANDALONE BASELINE 3: LINEAR REGRESSION SAHAJA")
    print(f"     Dataset: {dataset_name} (N={len(df)})")
    print("=================================================================")
    print(f"RMSE (Root Mean Square Error) : {rmse:.4f} saat")
    print(f"MAE  (Mean Absolute Error)    : {mae:.4f} saat")
    print(f"R2 Score (Pekali Penentuan)   : {r2:.4f}")

    plt.figure(figsize=(6.5, 4.8))
    plt.scatter(y_test, y_pred, alpha=0.75, color='#e74c3c', label='Ramalan Linear Regression')
    min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1.5, label='Garis Ideal (Sebenar = Ramalan)')
    plt.title(f"Standalone Linear Regression (RMSE = {rmse:.4f}s)")
    plt.xlabel("Masa Kitaran Sebenar (saat)")
    plt.ylabel("Masa Kitaran Ramalan (saat)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("result_04_standalone_lr.png", dpi=300)
    print("[BERJAYA] Graf disimpan: result_04_standalone_lr.png")
    plt.show()

if __name__ == '__main__':
    run_standalone_lr()