import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import seaborn as sns

"""
==============================================================================
STEP 2: MACHINE LEARNING (LINEAR REGRESSION)
Project : ETE697 Capstone Engineering Design Project
Author  : Muhammad Syahirul Bin Masri
Scope   : Melatih model Linear Regression untuk meramal degradasi masa kitaran
==============================================================================
"""

def run_linear_regression():
    # 1. Baca fail dataset akhir yang telah dibersihkan
    filepath = 'conveyor_clean_dataset_final.csv'
    
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"[RALAT] Fail '{filepath}' tidak dijumpai. Sila run skrip Langkah 1 dahulu.")
        return

    print("==========================================================")
    print("  MEMULAKAN LATIHAN MODEL LINEAR REGRESSION")
    print("==========================================================")
    
    # 2. Penyediaan Features (X) & Label Target (y)
    # y = Apa yang kita nak ramal (Total Masa Kitaran)
    y = df['Total_Cycle_seconds']
    
    # X = Data input (Nombor kitaran dan Kategori Kelajuan)
    # Kita guna pd.get_dummies untuk tukar teks kategori (Low, Medium, Max) jadi nombor (0 dan 1)
    X = pd.get_dummies(df[['Global_Cycle_Number', 'Category']], drop_first=True)
    
    # 3. Pecahkan data: 80% untuk Train (Latihan), 20% untuk Test (Ujian)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"[*] Jumlah Data Latihan (Train) : {len(X_train)} kitaran")
    print(f"[*] Jumlah Data Ujian (Test)    : {len(X_test)} kitaran\n")
    
    # 4. Latih Model (Model Fitting)
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    # 5. Buat Ramalan (Prediction) pada data Test
    y_pred = lr_model.predict(X_test)
    
    # 6. Analisis Prestasi Model (Metrics)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("==========================================================")
    print("  KEPUTUSAN PRESTASI MODEL (METRICS)")
    print("==========================================================")
    print(f"  - R² Score (Ketepatan Model) : {r2:.3f} (Mendekati 1.0 = Sangat Baik)")
    print(f"  - RMSE (Purata Ralat Masa)   : {rmse:.3f} saat")
    print(f"  - MAE (Ralat Mutlak Purata)  : {mae:.3f} saat")
    
    print("\n==========================================================")
    print("  PENGARUH PEMBOLEH UBAH (COEFFICIENTS)")
    print("==========================================================")
    coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient/Pemberat': np.round(lr_model.coef_, 4)})
    print(coef_df)
    print("\n*(Nota: Coefficient positif bermaksud ia menyumbang kepada pertambahan masa kitaran)*")
    
    # 7. Simpan Graf Plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test, y=y_pred, color='#1f77b4', edgecolor='w', s=60, alpha=0.8, label='Data Ujian')
    
    # Lukis garis ideal (di mana Ramalan = Sebenar)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Garisan Ramalan Sempurna')
    
    plt.title('Prestasi Linear Regression: Sebenar vs Ramalan (Total Cycle Time)', fontsize=14, fontweight='bold')
    plt.xlabel('Masa Kitaran Sebenar / Actual (Saat)', fontsize=12)
    plt.ylabel('Masa Kitaran Ramalan / Predicted (Saat)', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    plot_filename = 'LR_Actual_vs_Predicted.png'
    plt.savefig(plot_filename, dpi=300)
    print(f"\n[BERJAYA] Graf plot telah disimpan sebagai '{plot_filename}'")
    plt.show()

if __name__ == '__main__':
    run_linear_regression()