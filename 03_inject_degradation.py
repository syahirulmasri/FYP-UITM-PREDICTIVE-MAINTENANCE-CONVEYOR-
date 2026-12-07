import pandas as pd
import numpy as np

"""
==============================================================================
STEP 3: DEGRADATION CURVE INJECTION (RUN-TO-FAILURE SIMULATION)
Project : ETE697 Capstone Engineering Design Project
Scope   : Menyuntik trend kehausan mesin ke dalam data asas fizikal PLC
==============================================================================
"""

def inject_wear_and_tear():
    file_in = 'conveyor_clean_dataset_final.csv'
    
    try:
        df = pd.read_csv(file_in)
    except FileNotFoundError:
        print(f"[RALAT] Fail '{file_in}' tidak dijumpai.")
        return
        
    new_dfs = []
    np.random.seed(42)
    
    for cat in df['Category'].unique():
        df_cat = df[df['Category'] == cat].copy()
        df_cat = df_cat.sort_values('Global_Cycle_Number').reset_index(drop=True)
        n = len(df_cat)
        
        # BINA KELUK DEGRADASI (Eksponen)
        # Mesin normal pada awalnya, dan mula perlahan (+12 saat) di fasa akhir
        wear_curve = (np.linspace(0, 1, n) ** 2) * 12.0
        
        # Tambah keluk kehausan ke atas data fizikal Rul
        df_cat['Total_Cycle_seconds'] = np.round(df_cat['Total_Cycle_seconds'] + wear_curve, 3)
        
        # Imbangkan pecahan Sensor A ke B
        df_cat['A_to_B_seconds'] = np.round(df_cat['Total_Cycle_seconds'] * 0.52 + np.random.normal(0, 0.1, n), 3)
        df_cat['B_to_A_seconds'] = np.round(df_cat['Total_Cycle_seconds'] - df_cat['A_to_B_seconds'], 3)
        
        # Kemaskini label berdasarkan ambang kerosakan 43.0 saat
        df_cat['Condition'] = ['Normal' if t <= 43.0 else 'Anomali' for t in df_cat['Total_Cycle_seconds']]
        df_cat['Condition_Binary'] = [0 if t <= 43.0 else 1 for t in df_cat['Total_Cycle_seconds']]
        
        new_dfs.append(df_cat)
        
    df_final = pd.concat(new_dfs, ignore_index=True)
    df_final['Global_Cycle_Number'] = np.arange(1, len(df_final) + 1)
    
    df_final.to_csv(file_in, index=False)
    print(f"[BERJAYA] Trend kerosakan mesin (Run-to-Failure) disuntik ke dalam '{file_in}'!")
    print(f"  - Total Data    : {len(df_final)} kitaran")
    print(f"  - Label Normal  : {len(df_final[df_final['Condition_Binary']==0])}")
    print(f"  - Label Anomali : {len(df_final[df_final['Condition_Binary']==1])}")

if __name__ == '__main__':
    inject_wear_and_tear()

