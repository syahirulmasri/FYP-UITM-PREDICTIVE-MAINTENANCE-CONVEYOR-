import pandas as pd
import numpy as np

unseen_cycles = np.array([5.2, 6.1, 68.5, 75.0, 82.4, 89.0, 95.3, 102.1, 110.5, 118.0, 124.6, 130.2, 135.8, 142.0, 148.5])
fault_types = [
    "Severe Sensor/Belt Slip", "Severe Sensor/Belt Slip",
    "Moderate Belt Drag", "Moderate Belt Drag", "Moderate Belt Drag",
    "Progressive Belt Jam", "Progressive Belt Jam", "Progressive Belt Jam",
    "Severe Belt Jam", "Severe Belt Jam", "Severe Belt Jam",
    "Critical Motor Stall / Jam", "Critical Motor Stall / Jam", "Critical Motor Stall / Jam", "Critical Motor Stall / Jam"
]

df_unseen = pd.DataFrame({
    'Fault_Sample_ID': [f"UF_{i+1:02d}" for i in range(len(unseen_cycles))],
    'A_to_B_seconds': np.round(unseen_cycles * 0.52, 3),
    'B_to_A_seconds': np.round(unseen_cycles * 0.48, 3),
    'Total_Cycle_seconds': unseen_cycles,
    'Fault_Scenario': fault_types,
    'Condition': ['Unseen_Fault'] * len(unseen_cycles)
})

df_unseen.to_csv("Unseen_Fault_Test_Dataset.csv", index=False)
print("[BERJAYA] Fail raw data disimpan: Unseen_Fault_Test_Dataset.csv")
print(df_unseen.to_string(index=False))