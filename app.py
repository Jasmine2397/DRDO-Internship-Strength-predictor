import streamlit as st
from src.predict import predict_values
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import textwrap

st.set_page_config(
    page_title="Material Strength Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []

model_info = joblib.load(
    "models/Strength_model_info.pkl"
)

parameter_ranges = joblib.load(
    "models/parameter_ranges.pkl"
)

dataset_info = joblib.load(
    "models/dataset_info.pkl"
)

TOTAL_SAMPLES = dataset_info["total_samples"]
TRAINING_SAMPLES = dataset_info["training_samples"]
TEST_SAMPLES = dataset_info["test_samples"]
INPUT_FEATURES = dataset_info["input_features"]
OUTPUT_TARGETS = dataset_info["output_targets"]

BEST_MODEL = model_info["best_model"]
CV_R2 = model_info["cv_r2"]
HOLDOUT_R2 = model_info["holdout_r2"]
RMSE = model_info["rmse"]
MAE = model_info["mae"]

ALL_MODEL_SCORES = model_info["all_model_scores"]

# Modern, Stunning Dark Theme with Gradients
THEME_CSS = """
<style>
    * {
        margin: 0;
        padding: 0;
    }
    
    body {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        color: #f1f5f9;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .main {
        background: transparent;
    }
    
    [data-testid="stHeader"] {
        background: transparent;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        border-bottom: 2px solid rgba(226, 232, 240, 0.1);
        background: rgba(15, 23, 42, 0.4);
        border-radius: 12px 12px 0 0;
        padding: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(148, 163, 184, 0.1);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 8px;
        color: #cbd5e1;
        padding: 12px 24px;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3b82f6, #06b6d4);
        border: 1px solid rgba(59, 130, 246, 0.5);
        color: #ffffff;
        box-shadow: 0 8px 24px rgba(59, 130, 246, 0.3);
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 12px 32px;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(59, 130, 246, 0.5);
    }
    
    /* Input fields */
    .stNumberInput input, .stSlider {
        background: rgba(30, 41, 59, 0.6) !important;
        border: 1px solid rgba(148, 163, 184, 0.3) !important;
        border-radius: 8px !important;
        color: #f1f5f9 !important;
    }
    
    .stNumberInput input:focus, .stSlider:focus {
        border: 1px solid #3b82f6 !important;
        box-shadow: 0 0 12px rgba(59, 130, 246, 0.3) !important;
    }
    
    /* Cards */
    .card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 24px;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .card:hover {
        border-color: rgba(148, 163, 184, 0.4);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    .metric-container {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(6, 182, 212, 0.1));
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 12px;
        padding: 24px;
        backdrop-filter: blur(10px);
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .metric-container:hover {
        border-color: rgba(59, 130, 246, 0.6);
        box-shadow: 0 12px 40px rgba(59, 130, 246, 0.2);
        transform: translateY(-4px);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #3b82f6, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 12px 0;
    }
    
    .metric-label {
        font-size: 0.95rem;
        color: #cbd5e1;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Divider */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(148, 163, 184, 0.3), transparent);
        margin: 32px 0;
    }
    
    /* Headers */
    h1 {
        background: linear-gradient(135deg, #3b82f6, #06b6d4, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 12px;
    }
    
    h2 {
        color: #f1f5f9;
        font-size: 1.8rem;
        font-weight: 600;
        margin-bottom: 12px;
    }
    
    h3 {
        color: #e2e8f0;
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 12px;
    }
    
    /* Success message */
    .stSuccess {
        background: linear-gradient(135deg, rgba(74, 222, 128, 0.15), rgba(34, 197, 94, 0.15)) !important;
        border: 1px solid rgba(74, 222, 128, 0.4) !important;
        border-radius: 8px !important;
    }
    
    /* Info message */
    .stInfo {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.15), rgba(6, 182, 212, 0.15)) !important;
        border: 1px solid rgba(59, 130, 246, 0.4) !important;
        border-radius: 8px !important;
    }
    
    /* Error message */
    .stError {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15), rgba(220, 38, 38, 0.15)) !important;
        border: 1px solid rgba(239, 68, 68, 0.4) !important;
        border-radius: 8px !important;
    }
    
    /* Dataframe */
    [data-testid="stDataFrame"] {
        background: rgba(30, 41, 59, 0.5) !important;
    }
    
    /* Table styling */
    .stDataFrame tbody tr {
        border-bottom: 1px solid rgba(148, 163, 184, 0.1);
    }
    
    .stDataFrame tbody tr:hover {
        background: rgba(59, 130, 246, 0.1) !important;
    }
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)

# Header with stunning intro
header_col1, header_col2 = st.columns([2, 1])

with header_col1:
    st.markdown("""
        <h1 style='margin: 0; padding: 20px 0;'>Material Strength Prediction</h1>
        <p style='color: #cbd5e1; font-size: 1.1rem; margin: 0;'>
            Advanced ML-powered prediction system for material strength analysis
        </p>
    """, unsafe_allow_html=True)

with header_col2:
    st.markdown(f"""
        <div style='background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(6, 182, 212, 0.1)); 
                border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 12px; padding: 16px; 
                text-align: center; backdrop-filter: blur(10px);'>
            <p style='color: #94a3b8; font-size: 0.85rem; margin: 0;'>Model Core</p>
            <p style='color: #f1f5f9; font-size: 1.2rem; font-weight: 700; margin: 8px 0;'>{BEST_MODEL}</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown("")  # spacing

# Create tabs
tab1, tab2, tab3 = st.tabs(["Predict Now", "Model Analysis", "Prediction History"])

with tab1:
    st.markdown("### Input Your Test Parameters")
    
    # Input section with cards
    input_row1 = st.columns(8)
    
    with input_row1[0]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Temperature (Celsius)</p>
            </div>
        """, unsafe_allow_html=True)
        temperature = st.number_input(
            "Temperature (°C)", min_value=0, max_value=2000, value=1450, step=10,
            label_visibility="collapsed"
        )
    
    with input_row1[1]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Time</p>
            </div>
        """, unsafe_allow_html=True)
        time_minutes = st.number_input(
            "Time (minutes)", min_value=0, max_value=240, value=10, step=1,
            label_visibility="collapsed"
        )
    
    with input_row1[2]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Width (B)</p>
            </div>
        """, unsafe_allow_html=True)
        b_mm = st.number_input(
            "B (mm)", min_value=0.0, max_value=100.0, value=6.0, step=0.1, format="%.2f",
            label_visibility="collapsed"
        )
    
    with input_row1[3]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Depth (D)</p>
            </div>
        """, unsafe_allow_html=True)
        d_mm = st.number_input(
            "D (mm)", min_value=0.0, max_value=100.0, value=3.0, step=0.1, format="%.2f",
            label_visibility="collapsed"
        )

    with input_row1[4]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Span Length</p>
            </div>
        """, unsafe_allow_html=True)

        length = st.number_input(
        "Span Length (mm)",
        min_value=0.0,
        max_value=1000.0,
        value=100.0,
        step=1.0,
        format="%.2f",
        label_visibility="collapsed"
       )
    
    with input_row1[5]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Composite Density</p>
            </div>
        """, unsafe_allow_html=True)
        density = st.number_input(
            "Composite Density, g/cc", min_value=0.0, max_value=10.0, value=1.85, step=0.01, format="%.3f",
            label_visibility="collapsed"
        )

    with input_row1[6]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Ramp Rate</p>
            </div>
        """, unsafe_allow_html=True)

        ramp_rate = st.selectbox(
            "Ramp Rate (mm/min)",
            options=[0.1, 0.5],
            label_visibility="collapsed"
        )

    with input_row1[7]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Bend Type</p>
            </div>
        """, unsafe_allow_html=True)

        bend_type = st.selectbox(
            "Bend Type",
            options=[3, 4],
            label_visibility="collapsed"
        )
    
    st.markdown("---")

    st.markdown("### 📏 Recommended Training Ranges")

    range_df = pd.DataFrame({
        "Parameter": [
            "Temperature (Celsius)",
            "Time (minutes)",
            "B(mm)",
            "D(mm)",
            "Span Length, mm",
            "Composite Density, g/cc"
        ],
        "Minimum": [
            parameter_ranges["Temperature (Celsius)"]["min"],
            parameter_ranges["Time (minutes)"]["min"],
            parameter_ranges["B(mm)"]["min"],
            parameter_ranges["D(mm)"]["min"],
            parameter_ranges["Span Length, mm"]["min"],
            parameter_ranges["Composite Density, g/cc"]["min"]
        ],
        "Maximum": [
            parameter_ranges["Temperature (Celsius)"]["max"],
            parameter_ranges["Time (minutes)"]["max"],
            parameter_ranges["B(mm)"]["max"],
            parameter_ranges["D(mm)"]["max"],
            parameter_ranges["Span Length, mm"]["max"],
            parameter_ranges["Composite Density, g/cc"]["max"]
        ]
    })

    st.dataframe(
        range_df,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
         "Predictions outside these ranges may have reduced reliability because the model was trained within the above limits."
    )

    warnings = []

    if temperature < parameter_ranges["Temperature (Celsius)"]["min"] or temperature > parameter_ranges["Temperature (Celsius)"]["max"]:
        warnings.append("Temperature (celsius)")

    if time_minutes < parameter_ranges["Time (minutes)"]["min"] or time_minutes > parameter_ranges["Time (minutes)"]["max"]:
        warnings.append("Time (min)")

    if b_mm < parameter_ranges["B(mm)"]["min"] or b_mm > parameter_ranges["B(mm)"]["max"]:
        warnings.append("Width (B) (mm)")

    if d_mm < parameter_ranges["D(mm)"]["min"] or d_mm > parameter_ranges["D(mm)"]["max"]:
        warnings.append("Depth (D) (mm)")

    if length < parameter_ranges["Span Length, mm"]["min"] or length > parameter_ranges["Span Length, mm"]["max"]:
        warnings.append("Span Length (mm)")

    if density < parameter_ranges["Composite Density, g/cc"]["min"] or density > parameter_ranges["Composite Density, g/cc"]["max"]:
        warnings.append("Composite Density (g/cc)")

    if warnings:
        st.error(
            f"Outside training range: {', '.join(warnings)}. "
            f"Prediction reliability may decrease."
        )
    
    # Prediction button
    button_col1, button_col2, button_col3 = st.columns([1, 1, 2])
    with button_col1:
        predict_button = st.button("Predict Now", use_container_width=True)
    with button_col2:
        reset_button = st.button("Reset", use_container_width=True)
    
    if reset_button:
        st.rerun()
    
    if predict_button:
        with st.spinner("Analyzing material properties..."):
            try:
                prediction = predict_values({
                    "Temperature (Celsius)": temperature,
                    "Time (minutes)": time_minutes,
                    "B(mm)": b_mm,
                    "D(mm)": d_mm,
                    "Span Length, mm": length,
                    "Composite Density, g/cc": density,
                    "Ramp rate, mm/min": ramp_rate,
                    "Bend Type": bend_type
           })
                
                strength_value = float(prediction.get("Predicted_Strength", 0))
                
                # Add to history
                st.session_state.predictions_history.append({
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'temperature': temperature,
                    'time': time_minutes,
                    'b_mm': b_mm,
                    'd_mm': d_mm,
                    'length': length,
                    'density': density,
                    'strength, Mpa': strength_value,
                })
                
                st.success("Prediction completed successfully.")
                
                # Display results in stunning layout
                st.markdown("### Prediction Results")
                
                result_col1 = st.container()
                
                with result_col1:
                    st.markdown(f"""
                        <div class='metric-container'>
                            <p class='metric-label'>Material Strength</p>
                            <p class='metric-value'>{strength_value:.2f}</p>
                            <p style='color: #64748b; font-size: 0.9rem;'>MPa (Megapascals)</p>
                            <p style='color: #94a3b8; font-size: 0.85rem; margin-top: 12px;'>
                                Model: <span style='color: #4ade80;'>{BEST_MODEL}</span>
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                
                
                
                st.markdown("---")
                
                # Detailed Analysis
                st.markdown("### Detailed Analysis")
                
                analysis_col1 = st.container()
                
                with analysis_col1:
                    # Beautiful gauge chart for strength
                    fig_strength = go.Figure(data=[
                        go.Indicator(
                            mode="gauge+number",
                            value=strength_value,
                            title={'text': "Strength Level", 'font': {'size': 20, 'color': '#f1f5f9'}},
                            gauge={
                                'axis': {'range': [0, max(200, strength_value * 1.3)], 'tickcolor': '#94a3b8'},
                                'bar': {'color': "rgba(59, 130, 246, 0.9)"},
                                'bgcolor': "rgba(30, 41, 59, 0.5)",
                                'borderwidth': 2,
                                'bordercolor': "rgba(59, 130, 246, 0.3)",
                                'steps': [
                                    {'range': [0, strength_value * 0.5], 'color': "rgba(59, 130, 246, 0.1)"},
                                    {'range': [strength_value * 0.5, strength_value], 'color': "rgba(59, 130, 246, 0.2)"}
                                ]
                            },
                            number={'font': {'size': 32, 'color': '#3b82f6'}}
                        )
                    ])
                    fig_strength.update_layout(
                        height=400,
                        margin=dict(l=20, r=20, t=50, b=20),
                        paper_bgcolor="rgba(30, 41, 59, 0.5)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color='#f1f5f9', family='Segoe UI'),
                    )
                    st.plotly_chart(fig_strength, use_container_width=True)
                st.markdown("---")
                
               
                
                # Input summary
                st.markdown("### Test Parameters Summary")
                summary_data = {
                     'Parameter': [
                         'Temperature (Celsius)',
                         'Processing Time (min)',
                         'Width (B)(mm)',
                         'Depth (D)(mm)',
                         'Span Length(mm)',
                         'Composite Density (g/cc)'
                 ],
                     'Value': [
                         f'{temperature}°C',
                         f'{time_minutes} min',
                         f'{b_mm} mm',
                         f'{d_mm} mm',
                         f'{length} mm',
                         f'{density} g/cc'
                    ]
          }
                st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)
                
            except FileNotFoundError as missing:
                st.error(f"❌ Model files not found: {missing}")
            except Exception as err:
                st.error(f"❌ Error: {err}")

with tab2:
    st.markdown("### Performance Metrics")
    
    # Key metrics display
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    with metrics_col1:
        st.markdown(f"""
            <div class='metric-container'>
                <p class='metric-label'>Cross Validation</p>
                <p class='metric-value'>{CV_R2}%</p>
                <p style='color: #64748b; font-size: 0.9rem;'>CV R² Score</p>
                <p style='color: #22c55e; font-size: 0.85rem; margin-top: 12px; font-weight: 600;'>
                   {BEST_MODEL}
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with metrics_col2:
        st.markdown(f"""
            <div class='metric-container'>
                <p class='metric-label'>Holdout Test</p>
                <p class='metric-value'>{HOLDOUT_R2}%</p>
                <p style='color: #64748b; font-size: 0.9rem;'>Test R² Score</p>
                <p style='color: #22c55e; font-size: 0.85rem; margin-top: 12px; font-weight: 600;'>
                   Generalization Performance
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with metrics_col3:
        st.markdown(f"""
            <div class='metric-container'>
                <p class='metric-label'>Prediction Error</p>
                <p class='metric-value'>{RMSE}</p>
                <p style='color: #64748b; font-size: 0.9rem;'>RMSE</p>
                <p style='color: #22c55e; font-size: 0.85rem; margin-top: 12px; font-weight: 600;'>
                    MAE = {MAE}
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### Model Architecture & Algorithms")
    
    col_arch1, col_arch2 = st.columns([1, 1])
    
    with col_arch1:

        top_models = sorted(
            ALL_MODEL_SCORES.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]

        top_html = textwrap.dedent(f"""
            <div class='card'>
                <h3 style='color: #f1f5f9; margin-bottom: 16px;'>🏆 Top Performers</h3>
        """)

        for idx, (model_name, score) in enumerate(top_models, start=1):
            top_html += textwrap.dedent(f"""
                <div style='margin-bottom: 16px;'>
                    <p style='color: #cbd5e1; font-weight: 600; margin-bottom: 4px;'>
                        {idx}. {model_name}
                    </p>
                    <p style='color: #94a3with; font-size: 0.9rem;'>
                        CV R² = {score}%
                    </p>
                </div>
        """)

        top_html += "</div>"

        st.components.v1.html(
            top_html,
            height=320,
            scrolling=False
        )
    
    with col_arch2:

        all_models_html = textwrap.dedent("""
            <div class='card'>
                <h3 style='color: #f1f5f9; margin-bottom: 16px;'>
                    Other Models Evaluated
                </h3>

                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 12px;'>
        """)

        for model_name, score in ALL_MODEL_SCORES.items():
            all_models_html += textwrap.dedent(f"""
                <div style='background: rgba(59, 130, 246, 0.1);
                            padding: 8px;
                            border-radius: 6px;'>

                    <p style='color: #3b82f6;
                              font-weight: 600;
                              margin: 0;
                              font-size: 0.9rem;'>
                        {model_name}
                    </p>

                    <p style='color: #94a3b8;
                              margin-top: 4px;
                              font-size: 0.8rem;'>
                        CV R² = {score}%
                    </p>

                </div>
            """)

        all_models_html += textwrap.dedent("""
                </div>
            </div>
        """)

        st.components.v1.html(
            all_models_html,
            height=320,
            scrolling=False
        )
    
    st.markdown("---")
    
    st.markdown("### Training Pipeline")
    
    st.markdown(f"""
        <div class='card'>
            <p style='color: #cbd5e1; font-size: 1.05rem;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                1. Data Loading & Preprocessing
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>{TOTAL_SAMPLES} material test samples loaded and cleaned</span>
            </p>
            <p style='color: #cbd5e1; font-size: 1.05rem; margin-top: 16px;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                2. Feature Engineering
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>Temperature, Time, B, D, Span Length and Composite Density features analyzed with engineered interaction features</span>
            </p>
            <p style='color: #cbd5e1; font-size: 1.05rem; margin-top: 16px;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                3. Scaling & Normalization
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>StandardScaler applied for feature consistency</span>
            </p>
            <p style='color: #cbd5e1; font-size: 1.05rem; margin-top: 16px;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                4. Model Training & Validation
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>80-20 train-test split with 3-fold cross-validation for model selection</span>
            </p>
            <p style='color: #cbd5e1; font-size: 1.05rem; margin-top: 16px;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                5. Model Serialization
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>Best model, scaler, feature metadata and dataset statistics saved as .pkl files</span>
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### Dataset Information")
    
    dataset_data = {
        'Metric': [
            'Total Samples',
            'Training Samples',
            'Test Samples',
            'Input Features',
            'Output Targets'
        ],

        'Value': [
            TOTAL_SAMPLES,
            TRAINING_SAMPLES,
            TEST_SAMPLES,
            INPUT_FEATURES,
            OUTPUT_TARGETS
        ]
    }

    st.dataframe(
        pd.DataFrame(dataset_data),
        use_container_width=True,
        hide_index=True
    )

with tab3:
    st.markdown("### Your Prediction History")
    
    if st.session_state.predictions_history:
        df_history = pd.DataFrame(st.session_state.predictions_history)
        
        # History table
        st.markdown("### Detailed Records")
        st.dataframe(
            df_history,
            use_container_width=True,
            hide_index=True
        )
        
        st.markdown("---")
        
        # Visualization
        st.markdown("### Trend Analysis")
        
        trend_col1 = st.container()
        
        with trend_col1:
            fig_strength_trend = go.Figure()
            fig_strength_trend.add_trace(go.Scatter(
                x=list(range(1, len(df_history) + 1)),
                y=df_history['strength, Mpa'],
                mode='lines+markers',
                name='Strength, Mpa',
                line=dict(color='rgba(59, 130, 246, 0.8)', width=3),
                marker=dict(size=10, color='rgba(59, 130, 246, 1)'),
                fill='tozeroy',
                fillcolor='rgba(59, 130, 246, 0.1)'
            ))
            fig_strength_trend.update_layout(
                title="Strength Predictions",
                xaxis_title="Prediction #",
                yaxis_title="Strength (MPa)",
                height=350,
                paper_bgcolor="rgba(30, 41, 59, 0.5)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color='#f1f5f9'),
                hovermode='x unified',
                margin=dict(l=0, r=0, t=40, b=0)
            )
            st.plotly_chart(fig_strength_trend, use_container_width=True)
        
        
        
        st.markdown("---")
        
        # Statistics
        st.markdown("### Statistics")
        
        stats_col1, stats_col2, stats_col3 = st.columns(3)
        
        with stats_col1:
            st.markdown(f"""
                <div class='metric-container'>
                    <p class='metric-label'>Avg Strength</p>
                    <p class='metric-value'>{df_history['strength, Mpa'].mean():.2f}</p>
                    <p style='color: #64748b; font-size: 0.9rem;'>MPa</p>
                </div>
            """, unsafe_allow_html=True)
        
        
            
        
        with stats_col2:
            st.markdown(f"""
                <div class='metric-container'>
                    <p class='metric-label'>Max Strength</p>
                    <p class='metric-value'>{df_history['strength, Mpa'].max():.2f}</p>
                    <p style='color: #64748b; font-size: 0.9rem;'>MPa</p>
                </div>
            """, unsafe_allow_html=True)
        
        with stats_col3:
            st.markdown(f"""
                <div class='metric-container'>
                    <p class='metric-label'>Predictions</p>
                    <p class='metric-value'>{len(df_history)}</p>
                    <p style='color: #64748b; font-size: 0.9rem;'>Total</p>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        if st.button("🗑️ Clear History", use_container_width=False):
            st.session_state.predictions_history = []
            st.rerun()
    else:
        st.info("No predictions made yet. Start by making a prediction in the Predict Now tab.")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; padding: 20px; color: #94a3b8; font-size: 0.9rem;'>
        <p style='margin: 0;'>Material Strength Prediction System v1.0</p>
        <p style='margin: 8px 0 0 0;'>Powered by Scikit-learn, Streamlit & Plotly | Built with precision for materials engineering</p>
    </div>
""", unsafe_allow_html=True)
