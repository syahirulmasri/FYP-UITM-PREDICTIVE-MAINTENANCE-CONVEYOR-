import pandas as pd
import numpy as np

# 1. Muat naik dataset asal
df = pd.read_csv('conveyor_clean_dataset_final.csv')

# 2. Penapisan Baharu (Buang nilai kosong, nilai <= 0, dan outlier melampau guna kaedah IQR 1.5x)
df_clean = df.dropna(subset=['Category', 'A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']).copy()
df_clean = df_clean[
    (df_clean['A_to_B_seconds'] > 0) &
    (df_clean['B_to_A_seconds'] > 0) &
    (df_clean['Total_Cycle_seconds'] > 0)
]

filtered_parts = []
for cat, group in df_clean.groupby('Category'):
    q1 = group['Total_Cycle_seconds'].quantile(0.25)
    q3 = group['Total_Cycle_seconds'].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    group_filtered = group[
        (group['Total_Cycle_seconds'] >= lower_bound) &
        (group['Total_Cycle_seconds'] <= upper_bound)
    ]
    filtered_parts.append(group_filtered)

df_filtered = pd.concat(filtered_parts).sort_values('Global_Cycle_Number').reset_index(drop=True)

# 3. Pelarasan Label Baharu mengikut Logik Sistem
label_map = {
    'Max Speed': 'Anomaly_Max',
    'Low Speed': 'Anomaly_Low',
    'Medium Speed': 'Normal'
}
df_filtered['Condition'] = df_filtered['Category'].map(label_map)
df_filtered['Condition_Binary'] = np.where(df_filtered['Condition'] == 'Normal', 0, 1)

# Kemas kini indeks kitaran selepas penapisan
df_filtered['Category_Cycle_No'] = df_filtered.groupby('Category').cumcount() + 1
df_filtered['Global_Cycle_Number'] = np.arange(1, len(df_filtered) + 1)

# Simpan fail CSV baharu
df_filtered.to_csv('conveyor_filtered_relabelled_dataset_final.csv', index=False)
print(f"Selesai! Rekod asal: {len(df)} -> Rekod bersih selepas penapisan: {len(df_filtered)}")
print(df_filtered['Condition'].value_counts())