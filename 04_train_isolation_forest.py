import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
import seaborn as sns

"""
==============================================================================
STEP 4: MACHINE LEARNING (ISOLATION FOREST ANOMALY DETECTION)
Project : ETE697 Capstone Engineering Design Project
Author  : Muhammad Syahirul Bin Masri
Scope   : Mengesan anomali/kerosakan konveyor menggunakan Isolation Forest
==============================================================================
"""

def run_isolation_forest():
    filepath = 'conveyor_clean_dataset_final.csv'
    
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"[RALAT] Fail '{filepath}' tidak dijumpai. Sila run skrip penyediaan data dahulu.")
        return

    print("==========================================================")
    print("  MEMULAKAN LATIHAN MODEL ISOLATION FOREST")
    print("==========================================================")
    
    # Pilih feature untuk pengesanan anomali (Global Cycle Number & Total Cycle Time)
    X = df[['Global_Cycle_Number', 'Total_Cycle_seconds']].copy()
    
    # Latih model Isolation Forest
    # contamination=0.15 bermaksud kita anggarkan sekitar 15% data akhir adalah fasa anomali/rosak
    iso_model = IsolationForest(contamination=0.15, random_state=42)
    
    # Model meramal: 1 = Normal, -1 = Anomali (Rosak)
    df['Anomaly_Prediction'] = iso_model.fit_predict(X)
    
    # Tukar format supaya senang dibaca (0 = Normal, 1 = Anomali)
    df['Anomaly_Binary'] = [0 if pred == 1 else 1 for pred in df['Anomaly_Prediction']]
    
    n_normal = len(df[df['Anomaly_Binary'] == 0])
    n_anomaly = len(df[df['Anomaly_Binary'] == 1])
    
    print("==========================================================")
    print("  KEPUTUSAN PENGESANAN ANOMALI")
    print("==========================================================")
    print(f"  - Jumlah Kitaran Normal  : {n_normal} kitaran")
    print(f"  - Jumlah Kitaran Anomali : {n_anomaly} kitaran")
    
    # Simpan Graf Plot Anomali
    plt.figure(figsize=(11, 6))
    
    # Plot titik Normal (Biru) dan Anomali (Merah)
    sns.scatterplot(
        data=df, 
        x='Global_Cycle_Number', 
        y='Total_Cycle_seconds', 
        hue='Anomaly_Binary', 
        palette={0: '#1f77b4', 1: '#d62728'}, 
        style='Anomaly_Binary',
        s=70, 
        alpha=0.8
    )
    
    # Garisan ambang anomali rujukan (43.0 saat)
    plt.axhline(y=43.0, color='orange', linestyle='--', linewidth=2, label='Ambang Batas Kritikal (43.0s)')
    
    plt.title('Isolation Forest: Pengesanan Anomali Degradasi Konveyor', fontsize=14, fontweight='bold')
    plt.xlabel('Urutan Kitaran Global (Global Cycle Number)', fontsize=12)
    plt.ylabel('Jumlah Masa Kitaran (Total Cycle Seconds)', fontsize=12)
    
    # Ubah label legend supaya kemas
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles=handles[-3:], labels=['Normal', 'Anomali (Kerosakan)', 'Ambang Kritikal (43.0s)'], loc='upper left')
    
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    plot_filename = 'Isolation_Forest_Anomaly_Plot.png'
    plt.savefig(plot_filename, dpi=300)
    print(f"\n[BERJAYA] Graf plot anomali telah disimpan sebagai '{plot_filename}'")
    plt.show()

if __name__ == '__main__':
    run_isolation_forest()