import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import seaborn as sns

"""
==============================================================================
STEP 2: MACHINE LEARNING (RANDOM FOREST REGRESSION)
Project : ETE697 Capstone Engineering Design Project
Author  : Muhammad Syahirul Bin Masri
Scope   : Melatih model Random Forest untuk meramal degradasi masa kitaran
==============================================================================
"""

def run_random_forest():
    filepath = 'conveyor_clean_dataset_final.csv'
    
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"[RALAT] Fail '{filepath}' tidak dijumpai. Sila run skrip Langkah 1 dahulu.")
        return

    print("==========================================================")
    print("  MEMULAKAN LATIHAN MODEL RANDOM FOREST")
    print("==========================================================")
    
    # Filter keselamatan berganda: Pastikan tiada anomali > 60s terlepas masuk
    df = df[df['Total_Cycle_seconds'] <= 60.0].copy()
    
    y = df['Total_Cycle_seconds']
    X = pd.get_dummies(df[['Global_Cycle_Number', 'Category']], drop_first=True)
    
    # 80% Train, 20% Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"[*] Jumlah Data Latihan (Train) : {len(X_train)} kitaran")
    print(f"[*] Jumlah Data Ujian (Test)    : {len(X_test)} kitaran\n")
    
    # Latih Model Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Ramalan Data Test
    y_pred = rf_model.predict(X_test)
    
    # Pengiraan Metrik
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    print("==========================================================")
    print("  KEPUTUSAN PRESTASI MODEL (METRICS)")
    print("==========================================================")
    print(f"  - R² Score (Ketepatan Model) : {r2:.3f} (Sangat Baik jika > 0.90)")
    print(f"  - RMSE (Purata Ralat Masa)   : {rmse:.3f} saat")
    print(f"  - MAE (Ralat Mutlak Purata)  : {mae:.3f} saat")
    
    print("\n==========================================================")
    print("  FEATURE IMPORTANCE (PENGARUH PEMBOLEH UBAH)")
    print("==========================================================")
    # Kira peratusan pengaruh pemboleh ubah
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Kepentingan (%)': np.round(rf_model.feature_importances_ * 100, 2)
    }).sort_values(by='Kepentingan (%)', ascending=False).reset_index(drop=True)
    print(importance_df)
    
    # Simpan Graf Plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test, y=y_pred, color='#2ca02c', edgecolor='w', s=60, alpha=0.8, label='Data Ujian')
    
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Garisan Ramalan Sempurna')
    
    plt.title('Prestasi Random Forest: Sebenar vs Ramalan (Total Cycle Time)', fontsize=14, fontweight='bold')
    plt.xlabel('Masa Kitaran Sebenar / Actual (Saat)', fontsize=12)
    plt.ylabel('Masa Kitaran Ramalan / Predicted (Saat)', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    plot_filename = 'RF_Actual_vs_Predicted.png'
    plt.savefig(plot_filename, dpi=300)
    print(f"\n[BERJAYA] Graf plot telah disimpan sebagai '{plot_filename}'")
    plt.show()

if __name__ == '__main__':
    run_random_forest()


