import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import time

NORMAL_RANGES = {
    "RBC": (4.2, 5.9),              # x10¹²/L
    "Hemoglobin": (13.5, 17.5),    # g/dL (male ref)
    "Hematocrit": (38.8, 50.0),    # %
    "MCV": (80, 100),              # fL
    "MCH": (27, 33),               # pg
    "MCHC": (32, 36),              # g/dL
    "RDW": (11.5, 14.5),           # %
    "WBC": (4.5, 11.0),            # x10⁹/L
    "Neutrophils": (40, 70),       # %
    "Lymphocytes": (20, 40),       # %
    "Monocytes": (2, 8),           # %
    "Eosinophils": (1, 4),         # %
    "Basophils": (0.5, 1),         # %
    "Platelets": (150, 450),       # x10⁹/L
    "MPV": (7.5, 11.5),            # fL
    "Reticulocyte": (0.5, 1.5)     # %
}

# Placeholder prediction, SHAP, recommendation functions
def predict_disease(cbc_data):
    return {
        "Healthy": 0.10,
        "Aplastic Anemia": 0.60,
        "MDS": 0.25,
        "Other": 0.05
    }

def get_shap_values(cbc_data):
    return {
        "Low Platelets": 0.35,
        "Low Hemoglobin": 0.30,
        "Low WBC": 0.20,
        "High MCV": 0.15
    }

def recommend_tests(prediction):
    if prediction == "Aplastic Anemia":
        return [
            "Bone marrow biopsy",
            "Viral panel (e.g., parvovirus B19)",
            "Vitamin B12/folate levels"
        ]
    elif prediction == "MDS":
        return [
            "Cytogenetic testing",
            "Bone marrow aspirate",
            "Flow cytometry"
        ]
    else:
        return ["No additional testing needed, monitor patient"]

# Custom CSS for layout, font sizing, and colors
def local_css():
    st.markdown("""
        <style>
        .stApp {
            background-color: #121212;
            color: #e0e0e0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        h1, h2, h3 {
            color: #4caf50;
        }
        .stNumberInput label,
        .stSelectbox label {
            color: #e0e0e0 !important;
        }
        .stButton>button {
            background-color: #388e3c;
            color: white;
            font-weight: bold;
            border-radius: 8px;
            padding: 10px 25px;
            transition: background-color 0.3s ease;
        }
        .stButton>button:hover {
            background-color: #66bb6a;
            cursor: pointer;
        }
        div[data-testid="stAlert"] {
            background-color: #052ca1 !important;
            margin-top: 20px;
            margin-bottom: 20px;
            font-size: 16px !important;
            border-radius: 8px !important;
        }
        div[data-testid="stAlert"] * {
            color: #e0e0e0 !important;
        }
        .fade-in {
            animation: fadeIn 1.5s ease-in;
        }
        @keyframes fadeIn {
            from {opacity: 0;}
            to {opacity: 1;}
        }
        /* Padding & margins for containers */
        .section-container {
            padding: 25px 20px;
            margin-bottom: 40px;
        }
        /* Larger & bold font for key results */
        .result-title {
            font-weight: 700;
            font-size: 1.4rem;
            margin-top: 30px;
            margin-bottom: 10px;
        }
        .larger-header {
        font-size: 2rem !important;
        font-weight: 700 !important;
        margin-top: 40px;
        margin-bottom: 10px;
        color: #4caf50;
        }
        /* Highlight box for top prediction */
        .highlight-box {
            background-color: #1b5e20;
            padding: 15px 25px;
            border-radius: 12px;
            margin-bottom: 30px;
            font-size: 1.8rem;
            font-weight: 700;
            color: #ffffff;
            max-width: 600px;
        }
        </style>
    """, unsafe_allow_html=True)

def landing_section():
    st.markdown("""
        <div class="fade-in" style="text-align:center; margin-bottom:40px;">
            <svg xmlns="http://www.w3.org/2000/svg" fill="#4caf50" height="100" width="100" viewBox="0 0 24 24">
                <path d="M19 3h-1V1h-2v2H8V1H6v2H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 
                2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zm0 16H5V8h14v11z"/>
                <path d="M7 10h5v2H7z"/>
            </svg>
            <h1>CBC Diagnostic Assistant</h1>
            <h3 style="color:#81c784; font-weight:400;">
                Early detection of Aplastic Anemia & MDS with an AI-powered CBC analysis
            </h3>
            <p style="color:#a5d6a7; max-width:600px; margin: auto;">
                An AI tool that helps clinicians identify bone marrow failure disorders early using complete blood count test data and test recommendations.
            </p>
        </div>
    """, unsafe_allow_html=True)

st.set_page_config(page_title="CBC Diagnostic Assistant", layout="wide")

local_css()
landing_section()

with st.container():
    st.markdown("<div class='section-container'>", unsafe_allow_html=True)

    st.header("Patient Information")
    col_info1, col_info2 = st.columns(2)
    with col_info1:
        age = st.number_input("Age (years)", min_value=0, max_value=120, step=1)
    with col_info2:
        sex = st.selectbox("Sex", ["Male", "Female", "Other"])

with st.container():
    st.header("Patient CBC Input")
    
    col1, col2, col3 = st.columns(3)

    with col1:
        rbc = st.number_input("RBC Count (x10¹²/L)", 0.0, 10.0, 4.5, format="%.2f")
        if rbc < NORMAL_RANGES["RBC"][0] or rbc > NORMAL_RANGES["RBC"][1]:
            st.warning(f"RBC is outside normal range {NORMAL_RANGES['RBC'][0]}–{NORMAL_RANGES['RBC'][1]}")

        hemoglobin = st.number_input("Hemoglobin (g/dL)", 0.0, 20.0, 13.5, format="%.2f")
        if hemoglobin < NORMAL_RANGES["Hemoglobin"][0] or hemoglobin > NORMAL_RANGES["Hemoglobin"][1]:
            st.warning(f"Hemoglobin is outside normal range {NORMAL_RANGES['Hemoglobin'][0]}–{NORMAL_RANGES['Hemoglobin'][1]}")

        hematocrit = st.number_input("Hematocrit (%)", 0.0, 60.0, 40.0, format="%.2f")
        if hematocrit < NORMAL_RANGES["Hematocrit"][0] or hematocrit > NORMAL_RANGES["Hematocrit"][1]:
            st.warning(f"Hematocrit is outside normal range {NORMAL_RANGES['Hematocrit'][0]}–{NORMAL_RANGES['Hematocrit'][1]}")

        mcv = st.number_input("Mean Corpuscular Volume (fL)", 50.0, 120.0, 90.0, format="%.2f")
        if mcv < NORMAL_RANGES["MCV"][0] or mcv > NORMAL_RANGES["MCV"][1]:
            st.warning(f"MCV is outside normal range {NORMAL_RANGES['MCV'][0]}–{NORMAL_RANGES['MCV'][1]}")

        mch = st.number_input("Mean Corpuscular Hemoglobin (pg)", 20.0, 40.0, 30.0, format="%.2f")
        if mch < NORMAL_RANGES["MCH"][0] or mch > NORMAL_RANGES["MCH"][1]:
            st.warning(f"MCH is outside normal range {NORMAL_RANGES['MCH'][0]}–{NORMAL_RANGES['MCH'][1]}")
            
        retic = st.number_input("Reticulocyte Count (%)", 0.0, 10.0, 1.0, format="%.2f")
        if retic < NORMAL_RANGES["Reticulocyte"][0] or retic > NORMAL_RANGES["Reticulocyte"][1]:
            st.warning(f"Reticulocyte count is outside normal range {NORMAL_RANGES['Reticulocyte'][0]}–{NORMAL_RANGES['Reticulocyte'][1]}")

    with col2:
        mchc = st.number_input("Mean Corpuscular Hemoglobin Conc. (g/dL)", 25.0, 40.0, 34.0, format="%.2f")
        if mchc < NORMAL_RANGES["MCHC"][0] or mchc > NORMAL_RANGES["MCHC"][1]:
            st.warning(f"MCHC is outside normal range {NORMAL_RANGES['MCHC'][0]}–{NORMAL_RANGES['MCHC'][1]}")

        rdw = st.number_input("Red Cell Distribution Width (%)", 10.0, 20.0, 13.0, format="%.2f")
        if rdw < NORMAL_RANGES["RDW"][0] or rdw > NORMAL_RANGES["RDW"][1]:
            st.warning(f"RDW is outside normal range {NORMAL_RANGES['RDW'][0]}–{NORMAL_RANGES['RDW'][1]}")

        wbc = st.number_input("White Blood Cells (x10⁹/L)", 0.0, 20.0, 7.0, format="%.2f")
        if wbc < NORMAL_RANGES["WBC"][0] or wbc > NORMAL_RANGES["WBC"][1]:
            st.warning(f"WBC is outside normal range {NORMAL_RANGES['WBC'][0]}–{NORMAL_RANGES['WBC'][1]}")

        neutrophils = st.number_input("Neutrophils (%)", 0.0, 100.0, 60.0, format="%.2f")
        if neutrophils < NORMAL_RANGES["Neutrophils"][0] or neutrophils > NORMAL_RANGES["Neutrophils"][1]:
            st.warning(f"Neutrophils is outside normal range {NORMAL_RANGES['Neutrophils'][0]}–{NORMAL_RANGES['Neutrophils'][1]}")

        lymphocytes = st.number_input("Lymphocytes (%)", 0.0, 100.0, 30.0, format="%.2f")
        if lymphocytes < NORMAL_RANGES["Lymphocytes"][0] or lymphocytes > NORMAL_RANGES["Lymphocytes"][1]:
            st.warning(f"Lymphocytes is outside normal range {NORMAL_RANGES['Lymphocytes'][0]}–{NORMAL_RANGES['Lymphocytes'][1]}")

    with col3:
        monocytes = st.number_input("Monocytes (%)", 0.0, 100.0, 5.0, format="%.2f")
        if monocytes < NORMAL_RANGES["Monocytes"][0] or monocytes > NORMAL_RANGES["Monocytes"][1]:
            st.warning(f"Monocytes is outside normal range {NORMAL_RANGES['Monocytes'][0]}–{NORMAL_RANGES['Monocytes'][1]}")

        eosinophils = st.number_input("Eosinophils (%)", 0.0, 100.0, 3.0, format="%.2f")
        if eosinophils < NORMAL_RANGES["Eosinophils"][0] or eosinophils > NORMAL_RANGES["Eosinophils"][1]:
            st.warning(f"Eosinophils is outside normal range {NORMAL_RANGES['Eosinophils'][0]}–{NORMAL_RANGES['Eosinophils'][1]}")

        basophils = st.number_input("Basophils (%)", 0.0, 100.0, 1.0, format="%.2f")
        if basophils < NORMAL_RANGES["Basophils"][0] or basophils > NORMAL_RANGES["Basophils"][1]:
            st.warning(f"Basophils is outside normal range {NORMAL_RANGES['Basophils'][0]}–{NORMAL_RANGES['Basophils'][1]}")

        platelets = st.number_input("Platelets (x10⁹/L)", 0, 1000, 250)
        if platelets < NORMAL_RANGES["Platelets"][0] or platelets > NORMAL_RANGES["Platelets"][1]:
            st.warning(f"Platelets is outside normal range {NORMAL_RANGES['Platelets'][0]}–{NORMAL_RANGES['Platelets'][1]}")

        mpv = st.number_input("Mean Platelet Volume (fL)", 5.0, 15.0, 10.0, format="%.2f")
        if mpv < NORMAL_RANGES["MPV"][0] or mpv > NORMAL_RANGES["MPV"][1]:
            st.warning(f"MPV is outside normal range {NORMAL_RANGES['MPV'][0]}–{NORMAL_RANGES['MPV'][1]}")

    analyze_button = st.button("Analyze Patient")

if analyze_button:
    cbc_data = {
        "RBC": rbc,
        "Hemoglobin": hemoglobin,
        "Hematocrit": hematocrit,
        "MCV": mcv,
        "MCH": mch,
        "MCHC": mchc,
        "RDW": rdw,
        "WBC": wbc,
        "Neutrophils": neutrophils,
        "Lymphocytes": lymphocytes,
        "Monocytes": monocytes,
        "Eosinophils": eosinophils,
        "Basophils": basophils,
        "Platelets": platelets,
        "MPV": mpv,
        "Reticulocyte": retic
    }

    with st.spinner('Analyzing CBC data with AI...'):
        time.sleep(1)

    results = predict_disease(cbc_data)
    top_prediction = max(results, key=results.get)

    with st.container():
        st.markdown('<div class="section-container">', unsafe_allow_html=True)
        st.markdown(f'<div class="highlight-box">Top Prediction: {top_prediction} ({results[top_prediction]*100:.1f}%)</div>', unsafe_allow_html=True)
        
        pred_df = pd.DataFrame.from_dict(results, orient='index', columns=["Probability"]).sort_values("Probability")
        fig, ax = plt.subplots(figsize=(6, 4))
        pred_df.plot(kind='barh', ax=ax, color='#4caf50', legend=False)
        ax.set_xlabel("Probability")
        ax.set_xlim(0, 1)
        ax.grid(axis='x', linestyle='--', alpha=0.7)
        st.pyplot(fig)

        st.markdown('<h2 class="larger-header">Key Factors (SHAP Analysis)</h2>', unsafe_allow_html=True)
        shap_values = get_shap_values(cbc_data)
        shap_df = pd.DataFrame.from_dict(shap_values, orient='index', columns=["Impact"])
        shap_df = shap_df.sort_values("Impact", ascending=True)

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        shap_df.plot(kind='barh', ax=ax2, legend=False, color="#4caf50")
        ax2.set_xlabel("Feature Importance")
        st.pyplot(fig2)

        st.subheader("Recommended Next Tests")
        recs = recommend_tests(top_prediction)
        for r in recs:
            st.markdown(f"- {r}")

        st.info("⚠️ This tool is for educational and research purposes only. Not a substitute for professional clinical judgment.")
        st.markdown('</div>', unsafe_allow_html=True)