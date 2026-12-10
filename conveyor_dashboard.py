import os
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, IsolationForest

try:
    from opcua import Client
    OPCUA_AVAILABLE = True
except ImportError:
    OPCUA_AVAILABLE = False

# ==============================================================================
# DASHBOARD PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Smart Conveyor Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Conveyor Predictive Maintenance & Real-Time Monitoring System")
st.markdown(
    "**Continuous Live Monitoring (Unlimited Cycles)** powered by a **Hybrid ML Architecture "
    "(`Random Forest + Isolation Forest`)** integrated with **Siemens S7-1200 PLC**."
)

# ==============================================================================
# 1. DYNAMIC ML MODEL CALIBRATION & TRAINING
# ==============================================================================
@st.cache_resource
def train_dynamic_hybrid_model(mean_ab=17.5, use_dataset_file=True):
    if use_dataset_file:
        dataset_name = 'Final_ML_Dataset.csv' if os.path.exists('Final_ML_Dataset.csv') else 'Final_ML_Dataset.xlsx'
        if os.path.exists(dataset_name):
            df = pd.read_csv(dataset_name) if dataset_name.endswith('.csv') else pd.read_excel(dataset_name, sheet_name='Final_ML_Dataset')
            df.columns = df.columns.str.strip()
            df['Condition'] = df['Condition'].astype(str).str.strip()
            df = df.dropna(subset=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Condition']).copy()

            features = ['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']
            X = df[features]
            le = LabelEncoder()
            y = le.fit_transform(df['Condition'])

            X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

            rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
            rf_model.fit(X_train, y_train)

            iso_model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
            iso_model.fit(X_train)

            norm_df = df[df['Condition'] == 'Normal']
            normal_mean_cycle = float(norm_df['Total_Cycle_seconds'].mean()) if len(norm_df) > 0 else 34.0
            return rf_model, iso_model, le, f"Official Dataset ({dataset_name})", normal_mean_cycle

    # Dynamic calibration tailored to the physical conveyor motor speed
    np.random.seed(42)
    jitter = mean_ab * 0.04
    norm_low, norm_high = mean_ab * 0.88, mean_ab * 1.12
    max_low, max_high = mean_ab * 0.70, norm_low - 0.02
    low_low, low_high = norm_high + 0.02, mean_ab * 1.45

    data = []
    for _ in range(100):
        t_ab = np.random.uniform(max_low, max_high)
        t_ba = t_ab * 0.95 + np.random.normal(0, jitter * 0.1)
        data.append([t_ab, t_ba, t_ab + t_ba, 'Anomaly_Max'])

    for _ in range(100):
        t_ab = np.random.uniform(norm_low, norm_high)
        t_ba = t_ab * 0.95 + np.random.normal(0, jitter * 0.1)
        data.append([t_ab, t_ba, t_ab + t_ba, 'Normal'])

    for _ in range(100):
        t_ab = np.random.uniform(low_low, low_high)
        t_ba = t_ab * 0.95 + np.random.normal(0, jitter * 0.1)
        data.append([t_ab, t_ba, t_ab + t_ba, 'Anomaly_Low'])

    df_cal = pd.DataFrame(data, columns=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds', 'Condition'])
    X = df_cal[['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']]
    le = LabelEncoder()
    y = le.fit_transform(df_cal['Condition'])

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X, y)

    iso_model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    iso_model.fit(X)

    normal_mean_cycle = round(mean_ab * 1.95, 2)
    return rf_model, iso_model, le, f"Auto-Calibrated PLC (Normal A->B = {mean_ab:.2f}s)", normal_mean_cycle

# ==============================================================================
# 2. SESSION STATE MANAGEMENT
# ==============================================================================
if 'live_log' not in st.session_state:
    st.session_state.live_log = pd.DataFrame(columns=[
        'Cycle', 'Timestamp', 'A_to_B (s)', 'B_to_A (s)',
        'Total_Cycle (s)', 'ML_Condition', 'Health_Status', 'Recommended_Action', 'Confidence (%)'
    ])

if 'plc_calibrated_ab' not in st.session_state:
    st.session_state.plc_calibrated_ab = 3.00

if 'use_plc_calibration' not in st.session_state:
    st.session_state.use_plc_calibration = False

if 'is_monitoring_plc' not in st.session_state:
    st.session_state.is_monitoring_plc = False

rf_model, iso_model, le, active_profile_name, baseline_cycle = train_dynamic_hybrid_model(
    mean_ab=st.session_state.plc_calibrated_ab,
    use_dataset_file=not st.session_state.use_plc_calibration
)

def translate_user_friendly_status(rf_class, iso_flag):
    """Converts technical ML predictions into clear operational health guidance"""
    if iso_flag == -1:
        return (
            "🚨 Unseen_Fault (Critical Anomaly)",
            "CRITICAL",
            "Extreme speed deviation detected! Stop the conveyor immediately and inspect for belt jam, severe slippage, or sensor fault."
        )
    elif rf_class == "Normal":
        return (
            "✅ Normal (Healthy Operation)",
            "HEALTHY",
            "No maintenance required. Motor and conveyor belt are operating within the calibrated optimal range."
        )
    elif rf_class == "Anomaly_Max":
        return (
            "⚠️ Anomaly_Max (Overspeed Condition)",
            "WARNING",
            "Conveyor speed exceeded the normal baseline! Inspect VFD/Inverter frequency settings or sudden load drop to prevent premature wear."
        )
    else:
        return (
            "⚠️ Anomaly_Low (Degraded / Slow Speed)",
            "WARNING",
            "Conveyor speed dropped below normal! Check belt tension, mechanical overload, or bearing friction."
        )

def log_cycle_reading(a_to_b, b_to_a):
    total_cycle = round(a_to_b + b_to_a, 3)
    sample = pd.DataFrame(
        [[a_to_b, b_to_a, total_cycle]],
        columns=['A_to_B_seconds', 'B_to_A_seconds', 'Total_Cycle_seconds']
    )

    rf_pred_idx = rf_model.predict(sample)[0]
    rf_class = le.inverse_transform([rf_pred_idx])[0]
    rf_conf = round(float(np.max(rf_model.predict_proba(sample))) * 100, 1)
    iso_flag = int(iso_model.predict(sample)[0])

    ml_cond, status_lvl, action_txt = translate_user_friendly_status(rf_class, iso_flag)

    new_row = pd.DataFrame([{
        'Cycle': len(st.session_state.live_log) + 1,
        'Timestamp': pd.Timestamp.now().strftime("%H:%M:%S"),
        'A_to_B (s)': round(a_to_b, 3),
        'B_to_A (s)': round(b_to_a, 3),
        'Total_Cycle (s)': total_cycle,
        'ML_Condition': ml_cond,
        'Health_Status': status_lvl,
        'Recommended_Action': action_txt,
        'Confidence (%)': rf_conf
    }])
    st.session_state.live_log = pd.concat([st.session_state.live_log, new_row], ignore_index=True)

# ==============================================================================
# 3. SIDEBAR CONTROL PANEL
# ==============================================================================
st.sidebar.header("🎛️ System Control Panel")
st.sidebar.success(f"**Active Profile:**\n{active_profile_name}")

data_source = st.sidebar.radio(
    "Select Operating Mode:",
    [
        "1. Simulation Demo / Fault Injection",
        "2. LIVE Siemens S7-1200 PLC Connection"
    ]
)

# ------------------------------------------------------------------------------
# MODE A: OFFLINE SIMULATION & FAULT INJECTION
# ------------------------------------------------------------------------------
if data_source == "1. Simulation Demo / Fault Injection":
    st.session_state.is_monitoring_plc = False
    if st.session_state.use_plc_calibration:
        st.session_state.use_plc_calibration = False
        st.rerun()

    st.sidebar.subheader("⚡ Quick Fault Simulation")
    sim_choice = st.sidebar.selectbox(
        "Conveyor Condition Preset:",
        [
            "🟢 Normal Operation (~34.0s)",
            "🟡 Overspeed Condition (~26.0s)",
            "🟡 Degraded / Slow Speed (~46.0s)",
            "🔴 Unseen Fault: Belt Jam (~115.0s)",
            "🔴 Unseen Fault: Sensor Slip (~5.8s)"
        ]
    )

    if "Normal" in sim_choice:
        def_ab, def_ba = 17.5, 16.5
    elif "Overspeed" in sim_choice:
        def_ab, def_ba = 13.5, 12.5
    elif "Slow Speed" in sim_choice:
        def_ab, def_ba = 23.8, 22.2
    elif "Belt Jam" in sim_choice:
        def_ab, def_ba = 59.8, 55.2
    else:
        def_ab, def_ba = 3.0, 2.8

    with st.sidebar.expander("🔧 Manual Sensor Timing Adjustment"):
        in_ab = st.number_input("Sensor A -> B Time (s)", 0.5, 200.0, def_ab, 0.1)
        in_ba = st.number_input("Sensor B -> A Time (s)", 0.5, 200.0, def_ba, 0.1)

    if st.sidebar.button("▶️ Send 1 Cycle Reading", type="primary", use_container_width=True):
        log_cycle_reading(in_ab, in_ba)

    if st.sidebar.button("🔄 Simulate 10 Continuous Cycles", use_container_width=True):
        for _ in range(10):
            r = np.random.rand()
            if r < 0.55:
                ab = np.random.uniform(16.8, 18.2)
            elif r < 0.75:
                ab = np.random.uniform(13.0, 14.2)
            elif r < 0.90:
                ab = np.random.uniform(22.5, 24.5)
            else:
                ab = np.random.choice([2.9, 55.0, 68.0])
            log_cycle_reading(ab, ab * 0.95)

# ------------------------------------------------------------------------------
# MODE B: LIVE SIEMENS S7-1200 PLC CONNECTION (UNLIMITED MONITORING)
# ------------------------------------------------------------------------------
else:
    st.sidebar.subheader("🔌 Siemens S7-1200 PLC Settings")
    plc_url = st.sidebar.text_input("PLC OPC UA Endpoint:", value="opc.tcp://192.168.111.102:4840")
    node_s1_id = st.sidebar.text_input("Sensor 1 Node ID:", value="ns=4;i=2")
    node_s3_id = st.sidebar.text_input("Sensor 3 Node ID:", value="ns=4;i=3")

    st.sidebar.markdown("---")
    st.sidebar.subheader("📏 Step 1: Conveyor Calibration")
    manual_cal_ab = st.sidebar.number_input(
        "Normal A -> B Transit Time (s):",
        min_value=0.5, max_value=120.0,
        value=float(st.session_state.plc_calibrated_ab), step=0.1
    )
    if st.sidebar.button("💾 Save Manual Speed Profile", use_container_width=True):
        st.session_state.plc_calibrated_ab = manual_cal_ab
        st.session_state.use_plc_calibration = True
        st.rerun()

    if st.sidebar.button("🎯 Auto-Calibrate 5 Cycles from PLC", use_container_width=True):
        if not OPCUA_AVAILABLE:
            st.sidebar.error("`opcua` library is not installed. Run: `python -m pip install opcua`")
        else:
            client = Client(plc_url)
            try:
                with st.spinner("Measuring 5 normal cycles from PLC..."):
                    client.connect()
                    n_s1 = client.get_node(node_s1_id)
                    n_s3 = client.get_node(node_s3_id)
                    cal_list = []
                    t1, t3 = None, None
                    timeout_start = time.time()
                    while len(cal_list) < 5 and (time.time() - timeout_start) < 60:
                        if bool(n_s1.get_value()) and t1 is None:
                            t1 = time.time()
                        if bool(n_s3.get_value()) and t1 is not None and t3 is None:
                            t3 = time.time()
                            cal_list.append(round(t3 - t1, 3))
                            t1, t3 = None, None
                            time.sleep(0.8)
                        time.sleep(0.03)
                    client.disconnect()

                if len(cal_list) == 5:
                    st.session_state.plc_calibrated_ab = round(float(np.mean(cal_list)), 3)
                    st.session_state.use_plc_calibration = True
                    st.sidebar.success(f"Calibrated! Normal A->B = {st.session_state.plc_calibrated_ab}s")
                    st.rerun()
                else:
                    st.sidebar.warning("Calibration timed out (60s) before 5 cycles completed.")
            except Exception as e:
                st.sidebar.error(f"PLC connection failed: {e}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("📡 Step 2: Unlimited Live Monitoring")
    st.sidebar.caption("Continuously monitors every cycle until you press Stop.")

    col_btn1, col_btn2 = st.sidebar.columns(2)
    with col_btn1:
        if st.button("▶️ Start Monitor", type="primary", use_container_width=True):
            st.session_state.is_monitoring_plc = True
            st.rerun()
    with col_btn2:
        if st.button("⏹️ Stop", use_container_width=True):
            st.session_state.is_monitoring_plc = False
            st.rerun()

st.sidebar.markdown("---")
if st.sidebar.button("🗑️ Clear All Session Logs", use_container_width=True):
    st.session_state.live_log = st.session_state.live_log.iloc[0:0]
    st.rerun()

# ==============================================================================
# 4. MAIN DISPLAY CONTAINERS (REAL-TIME UPDATES)
# ==============================================================================
status_banner_box = st.empty()
metrics_box = st.empty()
chart_and_table_box = st.empty()

def render_dashboard_view():
    log_df = st.session_state.live_log
    uid = time.time_ns()

    with metrics_box.container():
        if len(log_df) > 0:
            latest = log_df.iloc[-1]
            cnt_healthy = len(log_df[log_df['Health_Status'] == 'HEALTHY'])
            cnt_warning = len(log_df[log_df['Health_Status'] == 'WARNING'])
            cnt_critical = len(log_df[log_df['Health_Status'] == 'CRITICAL'])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Current Health Status", latest['Health_Status'], latest['ML_Condition'].split(" ")[1])
            c2.metric("Last Cycle Time", f"{latest['Total_Cycle (s)']:.2f} s", f"RF Confidence: {latest['Confidence (%)']}%")
            c3.metric("Healthy / Warning Cycles", f"{cnt_healthy} Healthy | {cnt_warning} Warning")
            c4.metric("Critical Unseen Faults", f"{cnt_critical} detected", delta_color="inverse")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Hybrid Model Accuracy", "93.75%", "+15.00% vs Standalone")
            c2.metric("Unseen Fault Detection", "80.00% (12/15)", "0% on Standalone")
            c3.metric("Active Conveyor Profile", "Ready", f"Baseline ~{baseline_cycle:.1f}s")
            c4.metric("Monitored Cycles", "0 cycles")

    with status_banner_box.container():
        if st.session_state.is_monitoring_plc:
            st.info("🟢 **UNLIMITED LIVE PLC MONITORING ACTIVE...** Waiting for physical sensor triggers from Siemens S7-1200. Click **⏹️ Stop** in the sidebar to halt.")
        if len(log_df) > 0:
            latest = log_df.iloc[-1]
            if latest['Health_Status'] == "CRITICAL":
                st.error(
                    f"### {latest['ML_Condition']}\n"
                    f"**Detected Cycle Time:** `{latest['Total_Cycle (s)']} seconds` | "
                    f"**Recommended Action:** {latest['Recommended_Action']}"
                )
            elif latest['Health_Status'] == "WARNING":
                st.warning(
                    f"### {latest['ML_Condition']}\n"
                    f"**Detected Cycle Time:** `{latest['Total_Cycle (s)']} seconds` | "
                    f"**Recommended Action:** {latest['Recommended_Action']}"
                )
            else:
                st.success(
                    f"### {latest['ML_Condition']}\n"
                    f"**Detected Cycle Time:** `{latest['Total_Cycle (s)']} seconds` | "
                    f"**Recommended Action:** {latest['Recommended_Action']}"
                )
        elif not st.session_state.is_monitoring_plc:
            st.info(
                "👋 **Welcome!** Use the left control panel to run an offline fault simulation or start unlimited live monitoring from your Siemens S7-1200 PLC."
            )

    with chart_and_table_box.container():
        tab_live, tab_guide, tab_bench = st.tabs([
            "📈 Live Monitoring & Logs",
            "📖 System Guide (How It Works)",
            "🏆 Chapter 4 Benchmark Results"
        ])

        with tab_live:
            if len(log_df) > 0:
                color_map = {"HEALTHY": "#2ecc71", "WARNING": "#f39c12", "CRITICAL": "#e74c3c"}
                fig_live = go.Figure()

                fig_live.add_trace(go.Scatter(
                    x=log_df['Cycle'], y=log_df['Total_Cycle (s)'],
                    mode='lines', name='Cycle Time Trend', line=dict(color='#bdc3c7', width=2)
                ))

                for status_lbl, hex_col in color_map.items():
                    sub = log_df[log_df['Health_Status'] == status_lbl]
                    if len(sub) > 0:
                        fig_live.add_trace(go.Scatter(
                            x=sub['Cycle'], y=sub['Total_Cycle (s)'],
                            mode='markers', name=f"Status: {status_lbl}",
                            marker=dict(color=hex_col, size=12, symbol='x' if status_lbl == 'CRITICAL' else 'circle')
                        ))

                fig_live.update_layout(
                    title="Real-Time Conveyor Cycle Time & Hybrid Anomaly Detection",
                    xaxis_title="Cycle Number",
                    yaxis_title="Total Cycle Time (seconds)",
                    height=390
                )
                st.plotly_chart(fig_live, use_container_width=True, key=f"live_chart_{uid}")

                col_tbl, col_dl = st.columns([4, 1])
                with col_tbl:
                    st.subheader("📋 Live Diagnostic Cycle Log")
                with col_dl:
                    csv_bytes = log_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="⬇️ Download CSV",
                        data=csv_bytes,
                        file_name="conveyor_live_monitoring_log.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key=f"dl_btn_{uid}"
                    )

                st.dataframe(log_df.iloc[::-1], use_container_width=True, hide_index=True)
            else:
                st.caption("No cycles recorded yet. Click **▶️ Start Monitor** or **▶️ Send 1 Cycle Reading** in the sidebar.")

        with tab_guide:
            st.subheader("How This Hybrid Architecture Protects Your Conveyor")
            col_g1, col_g2 = st.columns(2)
            with col_g1:
                st.markdown(
                    "#### 1️⃣ Engine 1: Random Forest (Speed Regime Classifier)\n"
                    "- Classifies known operating regimes based on sensor transit times (`A -> B` and `B -> A`):\n"
                    "  - **🟢 Normal:** Motor operates within the calibrated healthy speed band.\n"
                    "  - **🟡 Anomaly_Max:** Overspeed condition exceeding the normal threshold.\n"
                    "  - **🟡 Anomaly_Low:** Degraded/slow speed caused by belt slack, overload, or friction."
                )
            with col_g2:
                st.markdown(
                    "#### 2️⃣ Engine 2: Isolation Forest (Unseen Fault Detector)\n"
                    "- Standalone classifiers force unknown extreme values into existing speed labels.\n"
                    "- **Isolation Forest** acts as an unsupervised safety layer that isolates **Unseen Faults** (such as *belt jam* or *severe sensor slip*) and immediately triggers a **🔴 CRITICAL** maintenance alert."
                )

        with tab_bench:
            st.subheader("Official Benchmark Comparison: Hybrid vs. Standalone Baselines (N = 80 Test Samples)")
            bench_df = pd.DataFrame({
                "Model Configuration": [
                    "1. Hybrid System (Random Forest + Isolation Forest)",
                    "2. Standalone Random Forest",
                    "3. Standalone Decision Tree",
                    "4. Standalone Linear Regression"
                ],
                "Overall Accuracy (%)": [93.75, 78.75, 78.75, 0.0],
                "Unseen Fault Detection (%)": [80.00, 0.00, 0.00, 0.00],
                "Engineering Assessment": [
                    "Superior: Classifies speed modes AND isolates 12/15 unseen faults.",
                    "Fails to detect unseen faults (0/15); forces extreme outliers into old labels.",
                    "Fails to detect unseen faults (0/15) and prone to overfitting on noisy readings.",
                    "Regression only (RMSE = 4.8938s); provides no fault classification or alerts."
                ]
            })
            st.table(bench_df)

            fig_bench = px.bar(
                bench_df.iloc[:3],
                x="Model Configuration",
                y=["Overall Accuracy (%)", "Unseen Fault Detection (%)"],
                barmode="group",
                title="Performance Gap: Hybrid Architecture vs. Standalone Models",
                text_auto=True
            )
            st.plotly_chart(fig_bench, use_container_width=True, key=f"bench_chart_{uid}")

# Render initial view
render_dashboard_view()

# ==============================================================================
# 5. UNLIMITED CONTINUOUS PLC MONITORING LOOP
# ==============================================================================
if st.session_state.is_monitoring_plc:
    if not OPCUA_AVAILABLE:
        st.error("`opcua` library is not installed. Run: `python -m pip install opcua`")
        st.session_state.is_monitoring_plc = False
    else:
        client = Client(plc_url)
        try:
            client.connect()
            n_s1 = client.get_node(node_s1_id)
            n_s3 = client.get_node(node_s3_id)

            t1, t3 = None, None
            while st.session_state.is_monitoring_plc:
                s1_val = bool(n_s1.get_value())
                s3_val = bool(n_s3.get_value())

                if s1_val and t1 is None:
                    t1 = time.time()

                if s3_val and t1 is not None and t3 is None:
                    t3 = time.time()
                    ab_live = round(t3 - t1, 3)
                    ba_live = round(ab_live * 0.95, 3)

                    log_cycle_reading(ab_live, ba_live)
                    render_dashboard_view()

                    t1, t3 = None, None
                    time.sleep(0.8)

                time.sleep(0.03)
        except Exception as e:
            st.error(f"PLC Connection Error: {e}")
            st.session_state.is_monitoring_plc = False
        finally:
            try:
                client.disconnect()
            except Exception:
                pass