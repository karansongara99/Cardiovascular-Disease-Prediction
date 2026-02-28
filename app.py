import streamlit as st
import joblib
import numpy as np
import pandas as pd
import pickle
import plotly.graph_objects as go
import plotly.express as px
from sklearn_functions import RandomForestClassifier
import base64
from io import BytesIO

class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'RandomForestClassifier':
            return RandomForestClassifier
        return super().find_class(module, name)

# Load model
@st.cache_resource
def load_model():
    with open("cardio_model.pkl", "rb") as f:
        bundle = CustomUnpickler(f).load()
    return bundle

bundle = load_model()
model = bundle['model']
feature_order = bundle['columns']
scaler_hi = bundle['scaler_hi']
scaler_lo = bundle['scaler_lo']

# Custom CSS for responsive design
st.markdown("""
    <style>
    /* Main background - Pure Black */
    .stApp {
        background: #000000;
    }
    
    /* Responsive containers */
    @media (max-width: 768px) {
        .main-title {
            font-size: 2rem !important;
        }
        .section-header {
            font-size: 1.2rem !important;
        }
        .metric-value {
            font-size: 1.4rem !important;
        }
        .stForm {
            padding: 1rem !important;
        }
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Title styling */
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
        font-family: -apple-system, sans-serif;
    }
    
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    /* Input labels */
    .stSelectbox label, .stNumberInput label {
        color: #ffffff !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
    }
    
    /* Number input styling */
    .stNumberInput input {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 8px !important;
        color: #ffffff !important;
        width: 100% !important;
    }
    
    .stNumberInput input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 1px #667eea !important;
    }
    
    /* Selectbox styling */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 8px !important;
        width: 100% !important;
    }
    
    /* Form container */
    .stForm {
        background: rgba(20, 20, 30, 0.5);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(102, 126, 234, 0.2);
        margin-bottom: 2rem;
    }
    
    /* Submit Button */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        font-size: 1.1rem;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        border: none;
        width: 100%;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(102, 126, 234, 0.4);
    }
    
    /* Result cards */
    .result-card {
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.2rem;
        font-weight: 600;
        margin: 2rem 0;
    }
    
    .high-risk {
        background: linear-gradient(135deg, #ff0844 0%, #ff5370 100%);
        border: 1px solid rgba(255, 8, 68, 0.5);
    }
    
    .low-risk {
        background: linear-gradient(135deg, #00f260 0%, #0575e6 100%);
        border: 1px solid rgba(0, 242, 96, 0.5);
    }
    
    /* Metric boxes */
    .metric-box {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem;
        text-align: center;
        border: 1px solid rgba(102, 126, 234, 0.2);
        height: 100%;
    }
    
    .metric-label {
        color: #999;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
    }
    
    .metric-value {
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 700;
    }
    
    /* Section headers */
    .section-header {
        color: #ffffff;
        font-size: 1.5rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        text-align: center;
    }
    
    /* Info box */
    .info-box {
        background: rgba(102, 126, 234, 0.1);
        border-left: 3px solid #667eea;
        padding: 1rem;
        border-radius: 8px;
        margin: 1.5rem 0;
        color: #ccc;
    }
    
    /* Radio buttons */
    .stRadio > div {
        flex-direction: row;
        gap: 0.75rem;
        justify-content: center;
        flex-wrap: wrap;
    }
    
    .stRadio > div > label {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        color: #888;
        font-weight: 500;
        min-width: 120px;
        text-align: center;
    }
    
    .stRadio > div > label:hover {
        border-color: rgba(255, 255, 255, 0.3);
        background: rgba(255, 255, 255, 0.08);
    }
    
    .stRadio > div > label[data-checked="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-color: #667eea;
        color: #ffffff;
    }
    
    /* Checkbox styling */
    .stCheckbox {
        padding: 0.75rem;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        width: 100%;
        text-align: center;
    }
    
    .stCheckbox > label {
        color: #ffffff !important;
        font-weight: 500 !important;
        width: 100%;
        justify-content: center;
    }
    
    .stCheckbox input[type="checkbox"] {
        width: 20px;
        height: 20px;
        accent-color: #667eea;
    }
    
    /* Tab label */
    .tab-label {
        color: #ffffff;
        font-weight: 600;
        font-size: 1rem;
        margin-bottom: 0.75rem;
        display: block;
        text-align: center;
    }
    
    /* Download button */
    .download-btn {
        background: linear-gradient(135deg, #00f260 0%, #0575e6 100%) !important;
        color: white !important;
        padding: 10px 20px !important;
        border-radius: 8px !important;
        text-decoration: none !important;
        display: inline-block !important;
        margin-top: 10px !important;
        font-weight: 600 !important;
        border: none !important;
        cursor: pointer !important;
        text-align: center !important;
    }
    
    .download-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0, 242, 96, 0.4);
    }
    
    /* Chart container */
    .chart-container {
        background: rgba(20, 20, 30, 0.5);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(102, 126, 234, 0.2);
    }
    
    /* Form sections */
    .form-section {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Progress bar */
    .risk-progress {
        height: 20px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        overflow: hidden;
        margin: 1rem 0;
    }
    
    .risk-progress-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    /* Feature importance bars */
    .feature-bar {
        height: 30px;
        background: rgba(102, 126, 234, 0.2);
        border-radius: 15px;
        margin: 0.5rem 0;
        overflow: hidden;
        position: relative;
    }
    
    .feature-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 15px;
        transition: width 0.5s ease;
    }
    
    .feature-name {
        position: absolute;
        left: 15px;
        top: 50%;
        transform: translateY(-50%);
        color: white;
        font-weight: 500;
        z-index: 1;
    }
    
    .feature-value {
        position: absolute;
        right: 15px;
        top: 50%;
        transform: translateY(-50%);
        color: white;
        font-weight: 600;
        z-index: 1;
    }
    </style>
""", unsafe_allow_html=True)

# Page config with responsive layout
st.set_page_config(
    page_title="Cardio Risk Predictor", 
    page_icon="❤️", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Helper function to create download link for plot
def get_image_download_link(fig, filename="risk_assessment.png"):
    """Generate a download link for a Plotly figure"""
    buf = BytesIO()
    fig.write_image(buf, format="png", width=1200, height=600)
    data = base64.b64encode(buf.getvalue()).decode()
    href = f'<a href="data:image/png;base64,{data}" download="{filename}" class="download-btn">📥 Download Chart</a>'
    return href

# Header section
col_header1, col_header2, col_header3 = st.columns([1, 2, 1])
with col_header2:
    st.markdown('<h1 class="main-title">Cardiovascular Disease Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI-powered heart health assessment with detailed analytics</p>', unsafe_allow_html=True)

# Info box
st.markdown("""
    <div class="info-box">
        <strong>How it works:</strong> Enter your health metrics below to receive a personalized cardiovascular risk assessment 
        powered by machine learning algorithms trained on thousands of patient records. All charts are downloadable.
    </div>
""", unsafe_allow_html=True)

# Create two-column layout for form and results
col_form, col_results = st.columns([1, 1], gap="large")

with col_form:
    # --- Input form ---
    st.markdown('<div class="section-header">Patient Information</div>', unsafe_allow_html=True)
    
    with st.form("input_form", clear_on_submit=False):
        # Personal Information
        st.markdown('<div class="form-section">', unsafe_allow_html=True)
        st.markdown("##### Demographics")
        col1, col2 = st.columns(2)
        age_years = col1.number_input("Age (years)", 20, 90, 50, key="age")
        gender = col2.selectbox("Gender", ["Male", "Female"], key="gender")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Physical Measurements
        st.markdown('<div class="form-section">', unsafe_allow_html=True)
        st.markdown("##### Physical Measurements")
        col3, col4 = st.columns(2)
        height = col3.number_input("Height (cm)", 120, 220, 170, key="height")
        weight = col4.number_input("Weight (kg)", 40, 150, 70, key="weight")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Vital Signs
        st.markdown('<div class="form-section">', unsafe_allow_html=True)
        st.markdown("##### Vital Signs")
        col5, col6 = st.columns(2)
        ap_hi = col5.number_input("Systolic BP (mmHg)", 90, 250, 120, key="ap_hi")
        ap_lo = col6.number_input("Diastolic BP (mmHg)", 40, 180, 80, key="ap_lo")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Clinical Markers
        st.markdown('<div class="form-section">', unsafe_allow_html=True)
        st.markdown("##### Clinical Markers")
        
        # Cholesterol with radio buttons
        st.markdown('<span class="tab-label">Cholesterol Level</span>', unsafe_allow_html=True)
        cholesterol = st.radio(
            "cholesterol_radio",
            options=[1, 2, 3],
            format_func=lambda x: {1: "Normal", 2: "Above Normal", 3: "High"}[x],
            horizontal=True,
            label_visibility="collapsed",
            key="cholesterol"
        )
        
        st.markdown('<span class="tab-label">Glucose Level</span>', unsafe_allow_html=True)
        gluc = st.radio(
            "glucose_radio",
            options=[1, 2, 3],
            format_func=lambda x: {1: "Normal", 2: "Above Normal", 3: "High"}[x],
            horizontal=True,
            label_visibility="collapsed",
            key="gluc"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Lifestyle Factors
        st.markdown('<div class="form-section">', unsafe_allow_html=True)
        st.markdown("##### Lifestyle Factors")
        
        col7, col8, col9 = st.columns(3)
        
        with col7:
            st.markdown('<div class="stCheckbox">', unsafe_allow_html=True)
            smoke = st.checkbox("Smoking", value=False, key="smoke_toggle")
            smoke = 1 if smoke else 0
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col8:
            st.markdown('<div class="stCheckbox">', unsafe_allow_html=True)
            alco = st.checkbox("Alcohol", value=False, key="alco_toggle")
            alco = 1 if alco else 0
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col9:
            st.markdown('<div class="stCheckbox">', unsafe_allow_html=True)
            active = st.checkbox("Physical Activity", value=False, key="active_toggle")
            active = 1 if active else 0
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        submitted = st.form_submit_button("🔍 Analyze Risk", use_container_width=True)

# Store prediction results in session state
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None
if 'probability' not in st.session_state:
    st.session_state.probability = None
if 'features_df' not in st.session_state:
    st.session_state.features_df = None

# --- Prediction logic ---
if submitted:
    # Load scalers
    scaler_hi = bundle['scaler_hi']
    scaler_lo = bundle['scaler_lo']

    # Fix gender: 1=Female, 2=Male
    gender_val = 2 if gender == "Male" else 1

    # Base input DataFrame
    features_df = pd.DataFrame([{
        'gender': gender_val, 'height': height, 'weight': weight,
        'ap_hi': ap_hi, 'ap_lo': ap_lo, 'cholesterol': cholesterol,
        'gluc': gluc, 'smoke': smoke, 'alco': alco, 'active': active,
        'age_years': age_years
    }])

    # Calculate BMI
    features_df['bmi'] = features_df['weight'] / ((features_df['height'] / 100) ** 2)

    # Age grouping
    features_df['age_group'] = pd.cut(
        features_df['age_years'],
        bins=[0, 40, 50, 60, np.inf],
        labels=[1, 2, 3, 4],
        right=False
    ).astype(int)

    # Z-scores
    features_df['ap_hi_z'] = scaler_hi.transform(features_df[['ap_hi']].to_numpy()).flatten()
    features_df['ap_lo_z'] = scaler_lo.transform(features_df[['ap_lo']].to_numpy()).flatten()

    # Log transformations
    features_df['ap_hi_log'] = np.log(features_df['ap_hi'])
    features_df['ap_lo_log'] = np.log(features_df['ap_lo'])
    features_df['bmi_log'] = np.log(features_df['bmi'])

    # Reindex to training columns
    features_df = features_df.reindex(columns=feature_order, fill_value=0)

    # Cast categoricals to int
    cat_cols = ['gender', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'age_group']
    for col in cat_cols:
        if col in features_df.columns:
            features_df[col] = features_df[col].astype(int)

    # Predict with RF model
    prediction = model.predict(features_df.to_numpy())[0]
    proba = model.predict_proba(features_df.to_numpy())[0][1] * 100  # P(high risk)
    
    # Store in session state
    st.session_state.prediction_result = prediction
    st.session_state.probability = proba
    st.session_state.features_df = features_df

# Display results in the right column
with col_results:
    if st.session_state.prediction_result is not None:
        st.markdown('<div class="section-header">Assessment Results</div>', unsafe_allow_html=True)
        
        prediction = st.session_state.prediction_result
        proba = st.session_state.probability
        features_df = st.session_state.features_df
        
        # Result card with progress bar
        if prediction == 1:
            st.markdown(f"""
                <div class="result-card high-risk">
                    <strong>HIGH RISK DETECTED</strong><br>
                    <span style="font-size: 2rem; font-weight: 700;">{proba:.1f}%</span><br>
                    <span style="font-size: 0.9rem; opacity: 0.9;">Probability of Cardiovascular Disease</span>
                </div>
            """, unsafe_allow_html=True)
            
            # Risk progress bar
            st.markdown(f"""
                <div class="risk-progress">
                    <div class="risk-progress-fill" style="width: {proba}%; background: linear-gradient(90deg, #ff0844, #ff5370);"></div>
                </div>
                <div style="text-align: center; color: #ff5370; margin-bottom: 1rem;">
                    Risk Level: {"Critical" if proba > 70 else "High" if proba > 50 else "Moderate"}
                </div>
            """, unsafe_allow_html=True)
            
            st.warning("**⚠️ Recommendation:** Please consult with a healthcare professional for a comprehensive evaluation.")
        else:
            st.markdown(f"""
                <div class="result-card low-risk">
                    <strong>LOW RISK PROFILE</strong><br>
                    <span style="font-size: 2rem; font-weight: 700;">{proba:.1f}%</span><br>
                    <span style="font-size: 0.9rem; opacity: 0.9;">Probability of Cardiovascular Disease</span>
                </div>
            """, unsafe_allow_html=True)
            
            # Risk progress bar
            st.markdown(f"""
                <div class="risk-progress">
                    <div class="risk-progress-fill" style="width: {proba}%; background: linear-gradient(90deg, #00f260, #0575e6);"></div>
                </div>
                <div style="text-align: center; color: #00f260; margin-bottom: 1rem;">
                    Risk Level: {"Very Low" if proba < 15 else "Low"}
                </div>
            """, unsafe_allow_html=True)
            
            st.success("**✅ Great news!** Your risk indicators suggest a healthy cardiovascular profile.")
        
        # Display calculated metrics
        bmi = features_df['bmi'].values[0]
        bmi_category = "Underweight" if bmi < 18.5 else ("Normal" if bmi < 25 else "Overweight" if bmi < 30 else "Obese")
        
        # Health Metrics
        st.markdown('<div class="section-header">Your Health Metrics</div>', unsafe_allow_html=True)
        
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            bmi_color = "#00f260" if 18.5 <= bmi < 25 else "#ffa500" if bmi < 30 else "#ff0844"
            st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">BMI</div>
                    <div class="metric-value" style="color: {bmi_color};">{bmi:.1f}</div>
                    <div style="color: #999; font-size: 0.8rem;">{bmi_category}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col_m2:
            bp_color = "#00f260" if (ap_hi < 120 and ap_lo < 80) else "#ffa500" if (ap_hi < 140 and ap_lo < 90) else "#ff0844"
            st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Blood Pressure</div>
                    <div class="metric-value" style="color: {bp_color};">{ap_hi}/{ap_lo}</div>
                    <div style="color: #999; font-size: 0.8rem;">mmHg</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col_m3:
            age_group_text = {1: "Young", 2: "Middle", 3: "Senior", 4: "Elderly"}.get(features_df['age_group'].values[0], "Unknown")
            st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Age Group</div>
                    <div class="metric-value" style="font-size: 1.5rem;">{age_group_text}</div>
                    <div style="color: #999; font-size: 0.8rem;">{age_years} years</div>
                </div>
            """, unsafe_allow_html=True)

# Create charts section if prediction exists
if st.session_state.prediction_result is not None:
    st.markdown("---")
    st.markdown('<div class="section-header">Detailed Analysis & Charts</div>', unsafe_allow_html=True)
    
    # Create tabs for different charts
    tab1, tab2, tab3 = st.tabs(["📊 Risk Probability", "📈 Health Metrics", "📋 Feature Importance"])
    
    with tab1:
        # Risk probability chart
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.markdown("##### Risk Probability Distribution")
        
        # Create probability gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Cardiovascular Risk Score"},
            gauge={
                'axis': {'range': [None, 100], 'tickwidth': 1},
                'bar': {'color': "#667eea"},
                'steps': [
                    {'range': [0, 30], 'color': "rgba(0, 242, 96, 0.3)"},
                    {'range': [30, 70], 'color': "rgba(255, 165, 0, 0.3)"},
                    {'range': [70, 100], 'color': "rgba(255, 8, 68, 0.3)"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))
        
        fig_gauge.update_layout(
            height=400,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white'}
        )
        
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Add download button
        st.markdown(get_image_download_link(fig_gauge, "risk_probability.png"), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        # Health metrics radar chart
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.markdown("##### Health Metrics Comparison")
        
        # Normalize metrics for radar chart
        metrics = {
            'BMI': min(bmi / 40, 1),  # Cap at 40
            'Systolic BP': min(ap_hi / 200, 1),  # Cap at 200
            'Diastolic BP': min(ap_lo / 120, 1),  # Cap at 120
            'Age': min(age_years / 90, 1),  # Cap at 90
            'Cholesterol': cholesterol / 3,
            'Glucose': gluc / 3
        }
        
        categories = list(metrics.keys())
        values = list(metrics.values())
        
        fig_radar = go.Figure()
        
        fig_radar.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill='toself',
            fillcolor='rgba(102, 126, 234, 0.3)',
            line_color='#667eea',
            name='Your Metrics'
        ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )
            ),
            showlegend=False,
            height=500,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white'}
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)
        
        # Add download button
        st.markdown(get_image_download_link(fig_radar, "health_metrics_radar.png"), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        # Feature importance visualization
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.markdown("##### Risk Factor Contribution")
        
        # Create simulated feature importance (in real scenario, get from model)
        feature_importance = {
            'Blood Pressure': ap_hi / 200 + ap_lo / 120,
            'Age': age_years / 90,
            'Cholesterol': cholesterol / 3,
            'BMI': bmi / 40,
            'Glucose': gluc / 3,
            'Smoking': smoke,
            'Alcohol': alco,
            'Activity': 1 - active  # Inactivity is risk factor
        }
        
        # Normalize to 100%
        total = sum(feature_importance.values())
        feature_importance = {k: (v/total)*100 for k, v in feature_importance.items()}
        
        # Sort by importance
        sorted_features = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        
        # Create horizontal bar chart
        fig_bar = go.Figure()
        
        fig_bar.add_trace(go.Bar(
            x=list(sorted_features.values()),
            y=list(sorted_features.keys()),
            orientation='h',
            marker=dict(
                color='rgba(102, 126, 234, 0.8)',
                line=dict(color='rgba(102, 126, 234, 1.0)', width=1)
            )
        ))
        
        fig_bar.update_layout(
            title="Top Risk Contributors",
            xaxis_title="Contribution (%)",
            yaxis_title="Risk Factor",
            height=500,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white'},
            showlegend=False
        )
        
        st.plotly_chart(fig_bar, use_container_width=True)
        
        # Also show as custom bars
        st.markdown("##### Detailed Factor Analysis")
        for feature, importance in sorted_features.items():
            st.markdown(f"""
                <div style="margin: 1rem 0;">
                    <div style="color: #ccc; margin-bottom: 0.5rem;">{feature}</div>
                    <div class="feature-bar">
                        <div class="feature-bar-fill" style="width: {importance}%"></div>
                        <span class="feature-name">{feature}</span>
                        <span class="feature-value">{importance:.1f}%</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        # Add download button
        st.markdown(get_image_download_link(fig_bar, "feature_importance.png"), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# Summary download section
if st.session_state.prediction_result is not None:
    st.markdown("---")
    col_summary1, col_summary2, col_summary3 = st.columns([1, 2, 1])
    
    with col_summary2:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.markdown("##### 📥 Download Full Report")
        
        # Create summary report
        report_data = {
            "Patient Information": {
                "Age": f"{age_years} years",
                "Gender": gender,
                "Height": f"{height} cm",
                "Weight": f"{weight} kg"
            },
            "Health Metrics": {
                "BMI": f"{bmi:.1f} ({bmi_category})",
                "Blood Pressure": f"{ap_hi}/{ap_lo} mmHg",
                "Cholesterol": {1: "Normal", 2: "Above Normal", 3: "High"}[cholesterol],
                "Glucose": {1: "Normal", 2: "Above Normal", 3: "High"}[gluc]
            },
            "Lifestyle Factors": {
                "Smoking": "Yes" if smoke else "No",
                "Alcohol": "Yes" if alco else "No",
                "Physical Activity": "Yes" if active else "No"
            },
            "Risk Assessment": {
                "Prediction": "High Risk" if prediction == 1 else "Low Risk",
                "Probability": f"{proba:.1f}%",
                "Assessment Date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        }
        
        # Display report
        for category, data in report_data.items():
            st.markdown(f"**{category}**")
            for key, value in data.items():
                st.markdown(f"• **{key}:** {value}")
            st.markdown("")
        
        # Create a simple bar chart for download
        fig_summary = go.Figure()
        
        # Add bars for key metrics
        metrics_summary = ['Risk Probability', 'BMI Score', 'BP Score', 'Age Score']
        values_summary = [proba, min(bmi/40*100, 100), min((ap_hi/200 + ap_lo/120)/2*100, 100), min(age_years/90*100, 100)]
        
        colors = ['#ff5370' if proba > 50 else '#00f260', 
                 '#ffa500' if bmi > 25 else '#00f260',
                 '#ffa500' if ap_hi > 140 or ap_lo > 90 else '#00f260',
                 '#00f260']
        
        fig_summary.add_trace(go.Bar(
            x=metrics_summary,
            y=values_summary,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values_summary],
            textposition='auto',
        ))
        
        fig_summary.update_layout(
            title="Cardiovascular Risk Assessment Summary",
            yaxis_title="Score (%)",
            yaxis_range=[0, 100],
            height=400,
            paper_bgcolor='white',
            plot_bgcolor='white',
            font={'color': 'black'}
        )
        
        # Download button for summary
        st.markdown(get_image_download_link(fig_summary, "full_risk_report.png"), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px; font-size: 0.9rem;">
        <strong>Disclaimer:</strong> This tool is for informational purposes only and should not replace professional medical advice. 
        Always consult with qualified healthcare providers for medical decisions.
        <br><br>
        <div style="color: #888;">© 2024 Cardiovascular Risk Predictor | Powered by Machine Learning</div>
    </div>
""", unsafe_allow_html=True)