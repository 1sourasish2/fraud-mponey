import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# 1. Page Configuration
st.set_page_config(page_title="Fraud Guard AI | Analytics Dashboard", layout="wide")

# --- FIXED COLOR COMBINATIONS & CSS ---
st.markdown("""
    <style>
    /* Main background */
    .main { background-color: #f0f2f6; }
    
    /* Global Metric Box Styling */
    [data-testid="stMetric"] {
        background-color: #ffffff !important;
        border: 1px solid #d1d5db !important;
        border-radius: 12px !important;
        padding: 20px !important;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05) !important;
    }

    /* Fixing Visibility: Label (Top text) */
    [data-testid="stMetricLabel"] {
        color: #4b5563 !important; /* Dark Grey */
        font-weight: 600 !important;
        font-size: 16px !important;
    }

    /* Fixing Visibility: Value (The Big Numbers) */
    [data-testid="stMetricValue"] {
        color: #111827 !important; /* Near Black */
        font-weight: 800 !important;
    }
    
    /* Specific styling for the Fraud metric to make it pop */
    div[data-testid="stMetric"]:nth-child(2) [data-testid="stMetricValue"] {
        color: #dc2626 !important; /* Alert Red */
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    # Adjusted paths - ensure these match your folder structure
    model_path = 'models/fraud_model.pkl'
    encoder_path = 'models/encoder_mapping.pkl'
    if os.path.exists(model_path) and os.path.exists(encoder_path):
        model_data = joblib.load(model_path)
        encoder_mapping = joblib.load(encoder_path)
        return model_data, encoder_mapping
    return None, None

model_data, encoder_mapping = load_artifacts()

st.title("🛡️ Fraud Guard AI: Transaction Monitoring")
st.markdown("---")

# Defined Color Palette for Charts
FRAUD_COLOR = '#e11d48' # Rose Red
LEGIT_COLOR = '#10b981' # Emerald Green

if model_data is None:
    st.error("Model artifacts not found. Please run the training notebook first.")
else:
    st.sidebar.header("📁 Data Source")
    uploaded_file = st.sidebar.file_uploader("Upload Account Statement (CSV)", type="csv")

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, index_col=False)
            df.columns = [c.strip() for c in df.columns]
            
            # --- Preprocessing ---
            working_df = df.copy()
            working_df['transaction_date'] = pd.to_datetime(working_df['transaction_date'], errors='coerce').fillna(pd.Timestamp.now())
            working_df['previous_transaction_date'] = pd.to_datetime(working_df['previous_transaction_date'], errors='coerce').fillna(pd.Timestamp.now())
            working_df['time_diff_hours'] = (working_df['transaction_date'] - working_df['previous_transaction_date']).dt.total_seconds() / 3600
            working_df['hour'] = working_df['transaction_date'].dt.hour
            working_df['day_of_week'] = working_df['transaction_date'].dt.dayofweek

            features = model_data['features']
            for col, mapping in encoder_mapping.items():
                if col in working_df.columns:
                    working_df[col] = working_df[col].astype(str).apply(lambda x: mapping.index(x) if x in mapping else -1)

            # --- Prediction Logic ---
            prediction = model_data['model'].predict(working_df[features])
            probability = model_data['model'].predict_proba(working_df[features])[:, 1]

            df['Fraud_Status'] = ["FRAUD" if p == 1 else "LEGIT" for p in prediction]
            df['Risk_Score'] = probability

            # --- TOP METRICS (FIXED COLORS) ---
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Scanned", len(df))
            m2.metric("Fraud Detected", len(df[df['Fraud_Status'] == "FRAUD"]))
            m3.metric("Avg Risk Score", f"{df['Risk_Score'].mean()*100:.1f}%")
            m4.metric("High Risk (>90%)", len(df[df['Risk_Score'] > 0.9]))

            # --- VISUALIZATIONS ---
            st.markdown("### 📊 Fraud Analytics Insights")
            col_left, col_right = st.columns(2)

            with col_left:
                fig_pie = px.pie(df, names='Fraud_Status', title="Overall Status Distribution",
                                 hole=0.5, color='Fraud_Status',
                                 color_discrete_map={'FRAUD': FRAUD_COLOR, 'LEGIT': LEGIT_COLOR})
                fig_pie.update_layout(showlegend=True, margin=dict(t=40, b=0, l=0, r=0))
                st.plotly_chart(fig_pie, use_container_width=True)

                fig_hist = px.histogram(df, x='Risk_Score', color='Fraud_Status',
                                        title="Risk Score Density",
                                        nbins=30, barmode='overlay',
                                        color_discrete_map={'FRAUD': FRAUD_COLOR, 'LEGIT': LEGIT_COLOR})
                st.plotly_chart(fig_hist, use_container_width=True)

            with col_right:
                fraud_only = df[df['Fraud_Status'] == 'FRAUD']
                if not fraud_only.empty:
                    fig_bar = px.bar(fraud_only.groupby('channel').size().reset_index(name='count'), 
                                     x='channel', y='count', title="Fraud Incidents by Channel",
                                     template="plotly_white")
                    fig_bar.update_traces(marker_color=FRAUD_COLOR)
                    st.plotly_chart(fig_bar, use_container_width=True)
                else:
                    st.info("No fraud cases detected to show channel distribution.")

                fig_box = px.box(df, x='Fraud_Status', y='login_attempts', color='Fraud_Status',
                                 title="Login Behavior Patterns",
                                 color_discrete_map={'FRAUD': FRAUD_COLOR, 'LEGIT': LEGIT_COLOR})
                st.plotly_chart(fig_box, use_container_width=True)

            # --- DATA TABLE (HIGH CONTRAST) ---
            st.subheader("📋 Detailed Transaction Log")
            
            def style_fraud(row):
                if row.Fraud_Status == "FRAUD":
                    return ['background-color: #fee2e2; color: #991b1b; font-weight: bold'] * len(row)
                return [''] * len(row)

            st.dataframe(df.style.apply(style_fraud, axis=1), use_container_width=True)

        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("Waiting for account statement upload...")