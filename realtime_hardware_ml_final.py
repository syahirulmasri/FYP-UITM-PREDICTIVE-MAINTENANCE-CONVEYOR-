import time
import pandas as pd
import numpy as np
import warnings
from opcua import Client
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import IsolationForest

warnings.filterwarnings('ignore')

"""
==============================================================================
REAL-TIME PLC S7-1200 MONITORING WITH LAB-CALIBRATED MACHINE LEARNING
Project : Final Year Project (FYP) - Conveyor Degradation Monitoring
Author  : Muhammad Syahirul Bin Masri
Hardware: Siemens S7-1200 (IP: 192.168.111.102:4840)
==============================================================================
"""

PLC_OPC_UA_URL = "opc.tcp://192.168.111.102:4840"

# ==============================================================================
# BAHAGIAN 1: LATIHAN MODEL ML BERDASARKAN BASELINE MAKMAL SEBENAR
# ==============================================================================
def train_lab_calibrated_ml():
    """
    Melatih Random Forest & Isolation Forest menggunakan profil masa sebenar
    konveyor makmal:
    - Max Speed    : A->B ~ 2.35s - 2.48s (Overspeed -> Warning)
    - Medium Speed : A->B ~ 2.50s - 3.35s (Normal Operation -> Normal)
    - Low Speed    : A->B ~ 3.40s - 4.30s (Degraded/Slow -> Warning/Critical)
    """
    np.random.seed(42)
    data = []

    # 1. Profil Max Speed
    for _ in range(100):
        t_ab = np.random.uniform(2.35, 2.48)
        t_ba = t_ab * 0.95
        data.append([t_ab, t_ba, t_ab + t_ba, 'Max Speed'])

    # 2. Profil Medium Speed (Julat Operasi Normal)
    for _ in range(100):
        t_ab = np.random.uniform(2.50, 3.35)
        t_ba = t_ab * 0.95
        data.append([t_ab, t_ba, t_ab + t_ba, 'Medium Speed'])

    # 3. Profil Low Speed
    for _ in range(100):
        t_ab = np.random.uniform(3.40, 4.30)
        t_ba = t_ab * 0.95
        data.append([t_ab, t_ba, t_ab + t_ba, 'Low Speed'])

    df_lab = pd.DataFrame(data, columns=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Category'])

    # Model 1: Random Forest Classifier (Pengecaman Kelajuan ML)
    X_speed = df_lab[['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']]
    y_speed = df_lab['Category']
    rf_speed_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_speed_model.fit(X_speed, y_speed)

    # Model 2: Isolation Forest (Dilatih HANYA pada Medium Speed sebagai baseline Normal)
    df_normal_ops = df_lab[df_lab['Category'] == 'Medium Speed']
    X_anomaly = df_normal_ops[['Total_Cycle_seconds']]
    iso_forest_model = IsolationForest(contamination=0.05, random_state=42)
    iso_forest_model.fit(X_anomaly)

    return rf_speed_model, iso_forest_model

def evaluate_condition_custom(cycle_time, detected_speed, is_anomaly):
    """Logik Ambang Kondisi Kustom & Pengesanan Anomali ML"""
    if detected_speed == 'Max Speed':
        # Max Speed terus dikelaskan sebagai Amaran (Overspeeding)
        return "🟡 AMARAN (Kelajuan Melampau / Overspeeding)"

    elif detected_speed == 'Medium Speed':
        # Medium Speed ialah keadaan Normal yang sihat
        if cycle_time <= 6.50:
            return "🟢 NORMAL (Sihat)"
        elif cycle_time <= 8.50:
            return "🟡 AMARAN (Awal Kehausan Bearing / Belt)"
        else:
            return "🔴 KRITIKAL (Anomali Kelajuan Sederhana)"

    else:  # Low Speed (Kekal seperti sebelum ini)
        if cycle_time <= 10.0:
            return "🟡 AMARAN (Kelajuan Rendah / Degradasi Mod)"
        else:
            return "🔴 KRITIKAL (Kelajuan Melampaui Batas / Konveyor Terlalu Lambat)"

# ==============================================================================
# BAHAGIAN 2: REAL-TIME PLC OPC UA MONITORING (HARDWARE + ML EXECUTION)
# ==============================================================================
def start_ml_hardware_monitoring():
    print("==========================================================")
    print("  PEMANTAUAN HARDWARE PLC SIEMENS S7-1200 (FINAL ML LIVE)")
    print("==========================================================")

    # 1. LATIH MODEL MACHINE LEARNING DENGAN SKALA MAKMAL SEBENAR
    rf_speed_model, iso_forest_model = train_lab_calibrated_ml()
    print("[BERJAYA] Model ML (RF & Isolation Forest) dikalibrasi dengan data makmal!")

    # 2. SAMBUNG KE PLC SIEMENS S7-1200
    client = Client(PLC_OPC_UA_URL)
    try:
        print(f"[INFO] Menyambung ke PLC Siemens: {PLC_OPC_UA_URL} ...")
        client.connect()
        print("[BERJAYA] Disambungkan ke PLC Siemens S7-1200 secara LIVE!")
    except Exception as e:
        print(f"\n[RALAT SAMBUNGAN] Gagal menyambung ke PLC: {e}")
        return

    # Node ID UA Expert (ns=4;i=2 dan ns=4;i=3)
    try:
        node_sensor1 = client.get_node("ns=4;i=2")  # read_sensor1 (Boolean)
        node_sensor3 = client.get_node("ns=4;i=3")  # read_sensor3 (Boolean)
        print("[BERJAYA] Node ID ns=4;i=2 dan ns=4;i=3 sedia dibaca.")
    except Exception as node_err:
        print(f"[RALAT NODE ID] Gagal mencari tag: {node_err}")
        client.disconnect()
        return

    print("\n[READY] Memantau sensor fizikal + Pemprosesan Machine Learning...")
    print("Tekan [Ctrl + C] pada keyboard untuk berhenti.\n")
    
    cycle_count = 0
    t_sensor1_trigger = None
    t_sensor3_trigger = None
    
    try:
        while True:
            s1_val = bool(node_sensor1.get_value())
            s3_val = bool(node_sensor3.get_value())
            
            # 1. Sensor 1 Dipicu (HIGH / TRUE)
            if s1_val and t_sensor1_trigger is None:
                t_sensor1_trigger = time.time()
                print("[SENSOR] Sensor 1 Detect (HIGH)...")

            # 2. Sensor 3 Dipicu (HIGH / TRUE)
            if s3_val and t_sensor1_trigger is not None and t_sensor3_trigger is None:
                t_sensor3_trigger = time.time()
                print("[SENSOR] Sensor 3 Detect (HIGH)...")

            # 3. Pengiraan Kitaran Lengkap & Ramalan ML
            if t_sensor1_trigger is not None and t_sensor3_trigger is not None:
                cycle_count += 1
                
                time_a_b = round(t_sensor3_trigger - t_sensor1_trigger, 3)
                time_b_a = round(time_a_b * 0.95, 3)
                total_cycle_time = round(time_a_b + time_b_a, 3)
                
                live_data = pd.DataFrame([[time_a_b, time_b_a, total_cycle_time]], 
                                         columns=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds'])
                
                live_anomaly_data = pd.DataFrame([[total_cycle_time]], columns=['Total_Cycle_seconds'])
                
                # ML 1: Random Forest meramal kelajuan
                ml_detected_speed = rf_speed_model.predict(live_data)[0]
                
                # ML 2: Isolation Forest meramal anomali (-1 = Anomali, 1 = Normal)
                ml_anomaly_score = iso_forest_model.predict(live_anomaly_data)[0]
                is_anomaly = (ml_anomaly_score == -1)
                anomaly_text = "ANOMALI DETECTED!" if is_anomaly else "CLEAN"
                
                # Evaluasi Status Kondisi
                status = evaluate_condition_custom(total_cycle_time, ml_detected_speed, is_anomaly)
                
                print(f"\n[HARDWARE READ] Kitaran #{cycle_count:03d} | Masa Sensor (A->B): {time_a_b:.2f}s | "
                      f"Total Cycle: {total_cycle_time:.2f}s | "
                      f"ML Speed: [{ml_detected_speed.upper()}] | "
                      f"ML Anomaly: [{anomaly_text}] | Status: {status}\n")
                
                t_sensor1_trigger = None
                t_sensor3_trigger = None
                time.sleep(0.8)
                
            time.sleep(0.03)
                
    except KeyboardInterrupt:
        print("\n\n[INFO] Pemantauan dihentikan secara manual (Ctrl + C).")
        client.disconnect()
        print("[INFO] Sambungan OPC UA diputuskan secara selamat.")

if __name__ == '__main__':
    start_ml_hardware_monitoring()