import os
import time
import pandas as pd
import numpy as np
import warnings
from opcua import Client
from sklearn.ensemble import RandomForestClassifier, IsolationForest

warnings.filterwarnings('ignore')

"""
==============================================================================
REAL-TIME PLC S7-1200 MONITORING WITH AUTO-CALIBRATED MACHINE LEARNING
Project : Final Year Project (FYP) - Conveyor Degradation Monitoring
Author  : Muhammad Syahirul Bin Masri
Hardware: Siemens S7-1200 (IP: 192.168.111.102:4840)
==============================================================================
"""

PLC_OPC_UA_URL = "opc.tcp://192.168.111.102:4840"
CALIBRATION_FILE = "calibrated_conveyor_baseline.csv"

# ==============================================================================
# BAHAGIAN 1: PENENTUKURAN & LATIHAN MODEL ML DINAMIK (MENGIKUT CONVEYOR SEMASA)
# ==============================================================================
def build_ml_from_normal_baseline(mean_ab, std_ab):
    """
    Membina model Random Forest & Isolation Forest secara dinamik berdasarkan
    masa transit normal (A -> B) konveyor fizikal yang sedang disambungkan.
    """
    np.random.seed(42)
    jitter = max(std_ab, mean_ab * 0.04)  # Toleransi variasi semula jadi ±4%

    # Sempadan dinamik mengikut fizik kelajuan motor konveyor baharu:
    # - Medium Speed (Normal) : mean_ab ± 12%
    # - Max Speed (Overspeed) : 70% hingga 88% daripada masa normal
    # - Low Speed (Degraded)  : 112% hingga 145% daripada masa normal
    norm_low, norm_high = mean_ab * 0.88, mean_ab * 1.12
    max_low, max_high = mean_ab * 0.70, norm_low - 0.02
    low_low, low_high = norm_high + 0.02, mean_ab * 1.45

    data = []
    for _ in range(100):
        t_ab = np.random.uniform(max_low, max_high)
        t_ba = t_ab * 0.95 + np.random.normal(0, jitter * 0.1)
        data.append([t_ab, t_ba, t_ab + t_ba, 'Max Speed'])

    for _ in range(100):
        t_ab = np.random.uniform(norm_low, norm_high)
        t_ba = t_ab * 0.95 + np.random.normal(0, jitter * 0.1)
        data.append([t_ab, t_ba, t_ab + t_ba, 'Medium Speed'])

    for _ in range(100):
        t_ab = np.random.uniform(low_low, low_high)
        t_ba = t_ab * 0.95 + np.random.normal(0, jitter * 0.1)
        data.append([t_ab, t_ba, t_ab + t_ba, 'Low Speed'])

    df_cal = pd.DataFrame(data, columns=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Category'])
    df_cal.to_csv(CALIBRATION_FILE, index=False)

    X_speed = df_cal[['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']]
    y_speed = df_cal['Category']
    rf_speed_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_speed_model.fit(X_speed, y_speed)

    df_normal_ops = df_cal[df_cal['Category'] == 'Medium Speed']
    iso_forest_model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    iso_forest_model.fit(df_normal_ops[['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']])

    return rf_speed_model, iso_forest_model, (norm_low * 1.95, norm_high * 1.95)

def evaluate_condition_dynamic(cycle_time, detected_speed, is_anomaly, normal_cycle_bounds):
    """Logik Penilaian Kondisi Dinamik mengikut penentukuran konveyor baharu"""
    _, upper_normal = normal_cycle_bounds

    if is_anomaly and detected_speed != 'Medium Speed':
        return "[KRITIKAL] Anomali Luar Jangka / Gangguan Mekanikal (Unseen Fault)"
    elif detected_speed == 'Max Speed':
        return "[AMARAN] Kelajuan Melampau (Overspeeding)"
    elif detected_speed == 'Medium Speed':
        if not is_anomaly and cycle_time <= upper_normal:
            return "[NORMAL] Operasi Sihat"
        else:
            return "[AMARAN] Awal Kehausan Bearing / Tali Sawat"
    else:  # Low Speed
        if cycle_time <= upper_normal * 1.25:
            return "[AMARAN] Kelajuan Rendah / Degradasi Ringan"
        else:
            return "[KRITIKAL] Konveyor Terlalu Perlahan / Beban Berlebihan"

# ==============================================================================
# BAHAGIAN 2: SAMBUNGAN PLC OPC UA & PEMANTAUAN LANGSUNG
# ==============================================================================
def start_ml_hardware_monitoring():
    print("==========================================================")
    print("  PEMANTAUAN HARDWARE PLC SIEMENS S7-1200 (AUTO-CALIBRATED)")
    print("==========================================================")

    client = Client(PLC_OPC_UA_URL)
    try:
        print(f"[INFO] Menyambung ke PLC Siemens: {PLC_OPC_UA_URL} ...")
        client.connect()
        print("[BERJAYA] Disambungkan ke PLC Siemens S7-1200 secara LIVE!")
    except Exception as e:
        print(f"\n[RALAT SAMBUNGAN] Gagal menyambung ke PLC: {e}")
        return

    try:
        node_sensor1 = client.get_node("ns=4;i=2")
        node_sensor3 = client.get_node("ns=4;i=3")
        print("[BERJAYA] Node ID ns=4;i=2 dan ns=4;i=3 sedia dibaca.")
    except Exception as node_err:
        print(f"[RALAT NODE ID] Gagal mencari tag: {node_err}")
        client.disconnect()
        return

    # Pilihan Penentukuran Konveyor Baharu
    print("\n--- TETAPAN PROFIL CONVEYOR BAHARU ---")
    print("1. Jalankan Auto-Calibration (Ukur 5 kitaran Normal pada conveyor baharu)")
    print("2. Masukkan masa purata A->B secara manual (contoh: 5.5 saat)")
    pilihan = input("Pilih mod (1 atau 2): ").strip()

    if pilihan == "1":
        print("\n[CALIBRATION] Jalankan conveyor pada kelajuan NORMAL untuk 5 kitaran...")
        cal_times = []
        t_s1 = None
        t_s3 = None
        while len(cal_times) < 5:
            s1 = bool(node_sensor1.get_value())
            s3 = bool(node_sensor3.get_value())
            if s1 and t_s1 is None:
                t_s1 = time.time()
            if s3 and t_s1 is not None and t_s3 is None:
                t_s3 = time.time()
                dt = round(t_s3 - t_s1, 3)
                cal_times.append(dt)
                print(f"  -> Kitaran Kalibrasi #{len(cal_times)}/5 direkod: A->B = {dt:.3f}s")
                t_s1, t_s3 = None, None
                time.sleep(0.8)
            time.sleep(0.03)
        mean_ab = float(np.mean(cal_times))
        std_ab = float(np.std(cal_times))
    else:
        mean_ab = float(input("Masukkan masa purata A->B Normal (saat): "))
        std_ab = mean_ab * 0.04

    rf_speed_model, iso_forest_model, normal_bounds = build_ml_from_normal_baseline(mean_ab, std_ab)
    print(f"\n[BERJAYA] Model ML dikalibrasi untuk conveyor baharu! (Normal A->B = {mean_ab:.2f}s)")
    print("[READY] Pemantauan langsung bermula. Tekan [Ctrl + C] untuk berhenti.\n")

    cycle_count = 0
    t_sensor1_trigger = None
    t_sensor3_trigger = None

    try:
        while True:
            s1_val = bool(node_sensor1.get_value())
            s3_val = bool(node_sensor3.get_value())

            if s1_val and t_sensor1_trigger is None:
                t_sensor1_trigger = time.time()
                print("[SENSOR] Sensor 1 Detect (HIGH)...")

            if s3_val and t_sensor1_trigger is not None and t_sensor3_trigger is None:
                t_sensor3_trigger = time.time()
                print("[SENSOR] Sensor 3 Detect (HIGH)...")

            if t_sensor1_trigger is not None and t_sensor3_trigger is not None:
                cycle_count += 1
                time_a_b = round(t_sensor3_trigger - t_sensor1_trigger, 3)
                time_b_a = round(time_a_b * 0.95, 3)
                total_cycle_time = round(time_a_b + time_b_a, 3)

                live_data = pd.DataFrame(
                    [[time_a_b, time_b_a, total_cycle_time]],
                    columns=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']
                )

                ml_detected_speed = rf_speed_model.predict(live_data)[0]
                ml_anomaly_score = iso_forest_model.predict(live_data)[0]
                is_anomaly = (ml_anomaly_score == -1)
                anomaly_text = "ANOMALI DETECTED!" if is_anomaly else "CLEAN"

                status = evaluate_condition_dynamic(total_cycle_time, ml_detected_speed, is_anomaly, normal_bounds)

                print(f"\n[HARDWARE READ] Kitaran #{cycle_count:03d} | Masa (A->B): {time_a_b:.2f}s | "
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