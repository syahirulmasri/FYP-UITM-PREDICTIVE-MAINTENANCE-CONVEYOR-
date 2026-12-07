import time
import warnings
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from opcua import Client
from sklearn.ensemble import RandomForestClassifier, IsolationForest

warnings.filterwarnings('ignore')

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="PLC Conveyor Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide"
)

PLC_OPC_UA_URL = "opc.tcp://192.168.111.102:4840"

# ==============================================================================
# LATIHAN MODEL MACHINE LEARNING (DI-CACHE SUPAYA PANTAS)
# ==============================================================================
@st.cache_resource
def train_lab_calibrated_ml():
    np.random.seed(42)
    data = []

    # 1. Profil Max Speed (A->B: ~2.35s - 2.48s -> Overspeed Warning)
    for _ in range(100):
        t_ab = np.random.uniform(2.35, 2.48)
        t_ba = t_ab * 0.95
        data.append([t_ab, t_ba, t_ab + t_ba, 'Max Speed'])

    # 2. Profil Medium Speed (A->B: ~2.50s - 3.35s -> Normal Operation)
    for _ in range(100):
        t_ab = np.random.uniform(2.50, 3.35)
        t_ba = t_ab * 0.95
        data.append([t_ab, t_ba, t_ab + t_ba, 'Medium Speed'])

    # 3. Profil Low Speed (A->B: ~3.40s - 4.30s -> Degraded/Slow Warning)
    for _ in range(100):
        t_ab = np.random.uniform(3.40, 4.30)
        t_ba = t_ab * 0.95
        data.append([t_ab, t_ba, t_ab + t_ba, 'Low Speed'])

    df_lab = pd.DataFrame(data, columns=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Category'])

    rf_speed_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_speed_model.fit(df_lab[['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']], df_lab['Category'])

    # Isolation Forest dilatih HANYA pada Medium Speed sebagai julat operasi Normal
    df_normal_ops = df_lab[df_lab['Category'] == 'Medium Speed']
    iso_forest_model = IsolationForest(contamination=0.05, random_state=42)
    iso_forest_model.fit(df_normal_ops[['Total_Cycle_seconds']])

    return rf_speed_model, iso_forest_model

def evaluate_condition_custom(cycle_time, detected_speed, is_anomaly):
    if detected_speed == 'Max Speed':
        return "AMARAN", "Kelajuan Melampau / Overspeeding", "warning"
    elif detected_speed == 'Medium Speed':
        if cycle_time <= 6.50:
            return "NORMAL", "Operasi Optimum & Sihat", "success"
        elif cycle_time <= 8.50:
            return "AMARAN", "Awal Kehausan Bearing / Belt", "warning"
        else:
            return "KRITIKAL", "Anomali Kelajuan Sederhana", "error"
    else:  # Low Speed
        if cycle_time <= 10.0:
            return "AMARAN", "Kelajuan Rendah / Degradasi Mod", "warning"
        else:
            return "KRITIKAL", "Kelajuan Melampaui Batas / Terlalu Lambat", "error"

# ==============================================================================
# INISIALISASI MEMORI SESI (SESSION STATE)
# ==============================================================================
if 'history' not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=[
        'Kitaran', 'Masa_Direkod', 'Sensor_A_to_B (s)', 'Total_Cycle (s)', 
        'ML_Speed', 'ML_Anomaly', 'Status', 'Keterangan'
    ])
if 'monitoring' not in st.session_state:
    st.session_state.monitoring = False

# ==============================================================================
# ANTARAMUKA PENGGUNA (UI HEADER & SIDEBAR)
# ==============================================================================
st.title("⚙️ Real-Time Conveyor Condition Monitoring System")
st.caption("Integrasi PLC Siemens S7-1200 (OPC UA) + Hybrid Machine Learning (Random Forest & Isolation Forest)")

with st.sidebar:
    st.header("🔌 Kawalan Sambungan PLC")
    opc_url = st.text_input("OPC UA Endpoint URL", value=PLC_OPC_UA_URL)
    st.markdown("**Node ID Aktif:**\n- Sensor 1: `ns=4;i=2`\n- Sensor 3: `ns=4;i=3`")
    
    col_btn1, col_btn2 = st.columns(2)
    if col_btn1.button("▶️ Mula Live", use_container_width=True):
        st.session_state.monitoring = True
    if col_btn2.button("⏹️ Henti", use_container_width=True):
        st.session_state.monitoring = False

    if st.button("🗑️ Padam Rekod Sejarah", use_container_width=True):
        st.session_state.history = st.session_state.history.iloc[0:0]
        st.rerun()

    st.divider()
    if not st.session_state.history.empty:
        csv_data = st.session_state.history.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Muat Turun Log Data (CSV)",
            data=csv_data,
            file_name="fyp_conveyor_live_log.csv",
            mime="text/csv",
            use_container_width=True
        )

rf_model, iso_model = train_lab_calibrated_ml()

# Ruang khas untuk kemas kini masa nyata (Placeholders)
status_banner = st.empty()
kpi_placeholder = st.empty()
chart_placeholder = st.empty()
table_placeholder = st.empty()

def render_dashboard():
    df_hist = st.session_state.history
    
    if df_hist.empty:
        status_banner.info("⏳ Menunggu pemicuan sensor fizikal dari konveyor makmal... Sila tekan 'Mula Live' dan lalukan beban pada konveyor.")
        with kpi_placeholder.container():
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Jumlah Kitaran", "0")
            c2.metric("Masa Kitaran Terkini", "0.00 s")
            c3.metric("Klasifikasi Kelajuan (RF)", "-")
            c4.metric("Pengesan Anomali (IF)", "-")
    else:
        latest = df_hist.iloc[-1]
        
        # Paparan Banner Status
        if latest['Status'] == "NORMAL":
            status_banner.success(f"🟢 **STATUS: NORMAL** — {latest['Keterangan']} (Kitaran #{int(latest['Kitaran'])})")
        elif latest['Status'] == "AMARAN":
            status_banner.warning(f"🟡 **STATUS: AMARAN** — {latest['Keterangan']} (Kitaran #{int(latest['Kitaran'])})")
        else:
            status_banner.error(f"🔴 **STATUS: KRITIKAL** — {latest['Keterangan']} (Kitaran #{int(latest['Kitaran'])})")

        # Kad KPI Utama
        with kpi_placeholder.container():
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Jumlah Kitaran", f"#{int(latest['Kitaran'])}")
            c2.metric("Masa Kitaran Terkini", f"{latest['Total_Cycle (s)']:.2f} s", f"A->B: {latest['Sensor_A_to_B (s)']:.2f} s")
            c3.metric("ML Speed (Random Forest)", latest['ML_Speed'])
            c4.metric("ML Anomaly (Isolation Forest)", latest['ML_Anomaly'])

        # Graf Trend Degradasi Masa Nyata
        with chart_placeholder.container():
            st.subheader("📈 Graf Trend Masa Kitaran Konveyor (Real-Time)")
            fig = px.line(
                df_hist, 
                x='Kitaran', 
                y='Total_Cycle (s)', 
                markers=True,
                color_discrete_sequence=['#00CC96']
            )
            fig.add_hline(y=4.85, line_dash="dash", line_color="orange", annotation_text="Ambang Max/Medium (4.85s)")
            fig.add_hline(y=6.50, line_dash="dash", line_color="orange", annotation_text="Ambang Medium/Low (6.50s)")
            fig.add_hline(y=10.0, line_dash="dash", line_color="red", annotation_text="Ambang Kritikal (10.0s)")
            fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig, use_container_width=True)

        # Jadual Log Terkini
        with table_placeholder.container():
            st.subheader("📋 Log Bacaan Sensor & Ramalan ML")
            st.dataframe(df_hist.iloc[::-1], use_container_width=True, height=250)

# Papar keadaan semasa sebelum masuk gelung
render_dashboard()

# ==============================================================================
# GELUNG PEMANTAUAN LIVE OPC UA
# ==============================================================================
if st.session_state.monitoring:
    client = Client(opc_url)
    try:
        client.connect()
        node_s1 = client.get_node("ns=4;i=2")
        node_s3 = client.get_node("ns=4;i=3")
        
        t_s1 = None
        t_s3 = None
        
        while st.session_state.monitoring:
            s1_val = bool(node_s1.get_value())
            s3_val = bool(node_s3.get_value())
            
            if s1_val and t_s1 is None:
                t_s1 = time.time()
                
            if s3_val and t_s1 is not None and t_s3 is None:
                t_s3 = time.time()
                
            if t_s1 is not None and t_s3 is not None:
                cycle_num = len(st.session_state.history) + 1
                time_ab = round(t_s3 - t_s1, 3)
                time_ba = round(time_ab * 0.95, 3)
                total_time = round(time_ab + time_ba, 3)
                
                # Ramalan ML
                live_df = pd.DataFrame([[time_ab, time_ba, total_time]], 
                                       columns=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds'])
                anom_df = pd.DataFrame([[total_time]], columns=['Total_Cycle_seconds'])
                
                pred_speed = rf_model.predict(live_df)[0]
                is_anom = (iso_model.predict(anom_df)[0] == -1)
                anom_label = "ANOMALI DETECTED!" if is_anom else "CLEAN"
                
                status_code, status_desc, _ = evaluate_condition_custom(total_time, pred_speed, is_anom)
                
                # Simpan rekod baharu
                new_row = pd.DataFrame([{
                    'Kitaran': cycle_num,
                    'Masa_Direkod': time.strftime("%H:%M:%S"),
                    'Sensor_A_to_B (s)': time_ab,
                    'Total_Cycle (s)': total_time,
                    'ML_Speed': pred_speed,
                    'ML_Anomaly': anom_label,
                    'Status': status_code,
                    'Keterangan': status_desc
                }])
                
                st.session_state.history = pd.concat([st.session_state.history, new_row], ignore_index=True)
                render_dashboard()
                
                t_s1 = None
                t_s3 = None
                time.sleep(0.8)
                
            time.sleep(0.03)
            
    except Exception as e:
        st.error(f"❌ Ralat Sambungan PLC OPC UA: {e}")
        st.session_state.monitoring = False
    finally:
        try:
            client.disconnect()
        except Exception:
            pass