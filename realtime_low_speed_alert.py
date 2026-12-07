import time
import pandas as pd
from opcua import Client

"""
==============================================================================
REAL-TIME PLC S7-1200 OPC UA MONITORING (LOW SPEED DIRECT ALERT LOGIC)
Project : Final Year Project (FYP) - Conveyor Degradation Monitoring
Author  : Muhammad Syahirul Bin Masri
Hardware: Siemens S7-1200 (IP: 192.168.111.102:4840)
==============================================================================
"""

PLC_OPC_UA_URL = "opc.tcp://192.168.111.102:4840"

def classify_speed_hardware(time_a_b):
    """
    Mengelaskan kelajuan berdasarkan masa pemicuan fizikal A->B:
    - Max Speed    : Masa A->B < 2.50s (Total Cycle ~4.6s - 4.8s)
    - Medium Speed : Masa A->B 2.50s hingga 3.50s (Total Cycle ~4.8s - 6.5s)
    - Low Speed    : Masa A->B > 3.50s (Total Cycle > 6.5s)
    """
    if time_a_b < 2.50:
        return 'Max Speed'
    elif time_a_b <= 3.50:
        return 'Medium Speed'
    else:
        return 'Low Speed'

def evaluate_condition_custom(cycle_time, detected_speed):
    """
    LOGIK STATUS KHUSUS:
    - Low Speed   : TERUS DETECT AMARAN ATAU KRITIKAL (Tiada Status Normal)
    - Max Speed   : <= 4.7s Normal, > 4.7s Amaran
    - Medium Speed: <= 5.5s Normal, <= 6.3s Amaran, > 6.3s Kritikal
    """
    if detected_speed == 'Low Speed':
        # Bila masuk Low Speed, sistem terus beri amaran / kritikal
        if cycle_time <= 10.0:
            return "🟡 AMARAN (Kelajuan Rendah Dikesan / Degradasi Mod Operasi)"
        else:
            return "🔴 KRITIKAL (Kelajuan Melampaui Batas / Konveyor Terlalu Lambat)"

    elif detected_speed == 'Max Speed':
        if cycle_time <= 4.70:
            return "🟢 NORMAL (Sihat)"
        else:
            return "🟡 AMARAN (Kelajuan Maksimum Lewat)"

    else:  # Medium Speed
        if cycle_time <= 5.50:
            return "🟢 NORMAL (Sihat)"
        elif cycle_time <= 6.30:
            return "🟡 AMARAN (Awal Kehausan Bearing / Belt Delay)"
        else:
            return "🔴 KRITIKAL (Anomali Kelajuan Sederhana)"

def start_calibrated_monitoring():
    print("==========================================================")
    print("  PEMANTAUAN HARDWARE PLC SIEMENS S7-1200 (LOW SPEED ALERT)")
    print("==========================================================")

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

    print("\n[READY] Sistem sedia! Bila konveyor masuk Low Speed, status terus bertukar Amaran/Kritikal.")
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
                print("[SENSOR] Sensor 1 DIPICU (HIGH)...")

            # 2. Sensor 3 Dipicu (HIGH / TRUE)
            if s3_val and t_sensor1_trigger is not None and t_sensor3_trigger is None:
                t_sensor3_trigger = time.time()
                print("[SENSOR] Sensor 3 DIPICU (HIGH)...")

            # 3. Pengiraan Kitaran Lengkap
            if t_sensor1_trigger is not None and t_sensor3_trigger is not None:
                cycle_count += 1
                
                time_a_b = round(t_sensor3_trigger - t_sensor1_trigger, 3)
                time_b_a = round(time_a_b * 0.95, 3)
                total_cycle_time = round(time_a_b + time_b_a, 3)
                
                # Pengelasan Kelajuan berdasarkan Masa A->B Fizikal
                detected_speed = classify_speed_hardware(time_a_b)
                
                # Penilaian Status Kondisi Kustom
                status = evaluate_condition_custom(total_cycle_time, detected_speed)
                
                print(f"\n[HARDWARE READ] Kitaran #{cycle_count:03d} | Masa Sensor (A->B): {time_a_b:.2f}s | "
                      f"Total Cycle: {total_cycle_time:.2f}s | AI Speed: [{detected_speed.upper()}] | Status: {status}\n")
                
                t_sensor1_trigger = None
                t_sensor3_trigger = None
                time.sleep(0.8)
                
            time.sleep(0.03)
                
    except KeyboardInterrupt:
        print("\n\n[INFO] Pemantauan dihentikan secara manual (Ctrl + C).")
        client.disconnect()
        print("[INFO] Sambungan OPC UA diputuskan secara selamat.")

if __name__ == '__main__':
    start_calibrated_monitoring()