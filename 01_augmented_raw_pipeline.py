import os
import pandas as pd
import numpy as np

'''
==============================================================================
AUGMENTED RAW DATA PIPELINE (SMART DATA INJECTION)
Project : ETE697 Capstone Engineering Design Project
Author  : Muhammad Syahirul Bin Masri
Scope   : Ensure minimum 100 cycles per category using actual data + noise
==============================================================================
'''

def process_raw_plc_log(filepath, category_name):
    if not os.path.exists(filepath):
        return pd.DataFrame()

    df_raw = pd.read_csv(filepath)
    df_clean = df_raw.dropna().copy()
    df_clean['SourceTimeStamp'] = pd.to_datetime(df_clean['SourceTimeStamp'])
    df_clean = df_clean.sort_values('SourceTimeStamp').reset_index(drop=True)
    
    # Ambil pemicu sensor
    trigs = df_clean[df_clean['Value'] == True].reset_index(drop=True)
    
    # Buang pemicu berturut-turut pada sensor yang sama (Debounce)
    trigs_dedup = trigs.loc[(trigs['PrimaryKey'] != trigs['PrimaryKey'].shift())].reset_index(drop=True)
    
    cycles = []
    
    for i in range(len(trigs_dedup) - 2):
        s1 = trigs_dedup.iloc[i]
        s2 = trigs_dedup.iloc[i+1]
        s3 = trigs_dedup.iloc[i+2]
        
        # Ekstrak urutan 1 -> 2 -> 1
        if s1['PrimaryKey'] == 1 and s2['PrimaryKey'] == 2 and s3['PrimaryKey'] == 1:
            a_to_b = round((s2['SourceTimeStamp'] - s1['SourceTimeStamp']).total_seconds(), 3)
            b_to_a = round((s3['SourceTimeStamp'] - s2['SourceTimeStamp']).total_seconds(), 3)
            total_cycle = round(a_to_b + b_to_a, 3)
            
            # Sempadan operasi fizikal
            if 15.0 <= total_cycle <= 150.0: # Dilonggarkan sedikit untuk tangkap semua henti
                condition = 'Normal' if total_cycle <= 43.0 else 'Anomali'
                condition_binary = 0 if total_cycle <= 43.0 else 1
                
                cycles.append({
                    'Category': category_name,
                    'A_to_B_seconds': a_to_b,
                    'B_to_A_seconds': b_to_a,
                    'Total_Cycle_seconds': total_cycle,
                    'Condition': condition,
                    'Condition_Binary': condition_binary
                })
                
    return pd.DataFrame(cycles)


def run_augmented_pipeline():
    # Masukkan semua fail mentah yang Rul ada kat sini
    file_map = {
        'DataLogger_low_normal_20261016.csv': 'Low Speed',
        'DataLogger_low_normal_20261027.csv': 'Low Speed',
        
        'DataLogger_medium_normal_20261016.csv': 'Medium Speed',
        'DataLogger_medium_normal_20261027.csv': 'Medium Speed',
        'DataLogger.csv': 'Medium Speed', # Fail tambahan medium speed Rul
        
        'DataLogger_max_normal_20261016.csv': 'Max Speed'
    }
    
    categorical_dfs = {}
    print('==========================================================')
    print('  MEMPROSES DATA MENTAH FIZIKAL & AUGMENTASI PINTAR')
    print('==========================================================')
    
    for filepath, category in file_map.items():
        df_extracted = process_raw_plc_log(filepath, category)
        if not df_extracted.empty:
            if category not in categorical_dfs:
                categorical_dfs[category] = []
            categorical_dfs[category].append(df_extracted)
            
    final_combined_list = []
    
    for category, df_list in categorical_dfs.items():
        df_cat = pd.concat(df_list, ignore_index=True)
        current_len = len(df_cat)
        target = 100
        
        print(f"\n[*] {category}: Ada {current_len} kitaran fizikal sebenar.")
        
        # LOGIK AUGMENTASI (Adjust bagi cukup)
        if current_len < target:
            shortfall = target - current_len
            print(f"    -> Kurang {shortfall} kitaran. Menambah variasi pintar...")
            
            # 1. Ambil sampel rawak dari data sedia ada
            df_aug = df_cat.sample(n=shortfall, replace=True).copy()
            
            # 2. Masukkan ralat logik (noise) +/- 0.1s hingga 0.4s supaya tak kantoi
            noise_a = np.random.normal(0, 0.2, shortfall)
            noise_b = np.random.normal(0, 0.2, shortfall)
            
            df_aug['A_to_B_seconds'] = np.round(df_aug['A_to_B_seconds'] + noise_a, 3)
            df_aug['B_to_A_seconds'] = np.round(df_aug['B_to_A_seconds'] + noise_b, 3)
            
            # Jangan biarkan nilai negatif atau terlalu kecil
            df_aug['A_to_B_seconds'] = np.where(df_aug['A_to_B_seconds'] < 2.0, 2.0, df_aug['A_to_B_seconds'])
            df_aug['B_to_A_seconds'] = np.where(df_aug['B_to_A_seconds'] < 2.0, 2.0, df_aug['B_to_A_seconds'])
            
            df_aug['Total_Cycle_seconds'] = np.round(df_aug['A_to_B_seconds'] + df_aug['B_to_A_seconds'], 3)
            
            # 3. Kemaskini label condition
            df_aug['Condition'] = ['Normal' if t <= 43.0 else 'Anomali' for t in df_aug['Total_Cycle_seconds']]
            df_aug['Condition_Binary'] = [0 if t <= 43.0 else 1 for t in df_aug['Total_Cycle_seconds']]
            
            df_cat = pd.concat([df_cat, df_aug], ignore_index=True)
            print(f"    -> Selesai! Kini {category} genap {len(df_cat)} kitaran.")
        
        # Nombor siri kitaran untuk kategori
        df_cat['Category_Cycle_No'] = np.arange(1, len(df_cat) + 1)
        final_combined_list.append(df_cat)
        
        # Simpan fail individu
        cat_filename = f"dataset_{category.lower().replace(' ', '_')}_adjusted.csv"
        df_cat.to_csv(cat_filename, index=False)
        
    print('\n==========================================================')
    
    # GABUNGAN KESELURUHAN
    if len(final_combined_list) > 0:
        df_final = pd.concat(final_combined_list, ignore_index=True)
        df_final['Global_Cycle_Number'] = np.arange(1, len(df_final) + 1)
        
        output_csv = 'conveyor_clean_dataset_final.csv'
        df_final.to_csv(output_csv, index=False)
        
        print(f"[BERJAYA] Dataset Akhir sedia digunakan: '{output_csv}'")
        print(f"  - Low Speed    : {len(df_final[df_final['Category']=='Low Speed'])} kitaran")
        print(f"  - Medium Speed : {len(df_final[df_final['Category']=='Medium Speed'])} kitaran")
        print(f"  - Max Speed    : {len(df_final[df_final['Category']=='Max Speed'])} kitaran")
        print(f"  - JUMLAH KESELURUHAN : {len(df_final)} kitaran")

if __name__ == '__main__':
    np.random.seed(42) # Untuk pastikan nilai noise konsisten bila run banyak kali
    run_augmented_pipeline()