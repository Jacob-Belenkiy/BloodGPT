# backend.py

import pandas as pd
import numpy as np
import random
import json
import joblib
import streamlit as st
from catboost import CatBoostClassifier
import shap
from google import genai
from google.genai import types


# ==============================================================================
# 1. LOAD PRE-TRAINED MODELS & ASSETS
# ==============================================================================
# This section loads the real, trained models saved from your notebook.

try:
    # --- Load Supporting Dictionaries and Lists from JSON ---
    with open("production_assets.json", "r") as f:
        prod_assets = json.load(f)
    
    FINAL_MODEL_FEATURES = prod_assets["final_model_features"]
    label_mapping = prod_assets["label_mapping"]

    print("✅ Supporting assets (feature list, label mapping) loaded successfully.")

    # --- Load the trained CatBoost Model ---
    model = CatBoostClassifier()
    model.load_model("catboost_model.cbm")
    print("✅ CatBoost model loaded successfully.")

    # --- Load the MAPIE Conformal Predictor ---
    mapie = joblib.load('mapie_predictor.joblib')
    print("✅ MAPIE predictor loaded successfully.")

    # --- Load the SHAP Explainer ---
    explainer = joblib.load('shap_explainer.joblib')
    print("✅ SHAP explainer loaded successfully.")

except FileNotFoundError as e:
    st.error(f"FATAL ERROR: A required model file was not found: {e}")
    st.info("Please ensure all model files (catboost_model.cbm, mapie_predictor.joblib, shap_explainer.joblib, production_assets.json) are in the same directory as backend.py")
    model, mapie, explainer, label_mapping, FINAL_MODEL_FEATURES = (None, None, None, {}, [])
except Exception as e:
    st.error(f"An unexpected error occurred while loading models: {e}")
    model, mapie, explainer, label_mapping, FINAL_MODEL_FEATURES = (None, None, None, {}, [])

# ==============================================================================
# 2. KNOWLEDGE BASES & DICTIONARIES (The "Expert Brain")
# ==============================================================================

# --- Tier 1: Sex-Specific Normal Ranges ---
NORMAL_RANGES_MALE = {
    'WBC': (4.0, 10.0), 'NEUTn': (2.0, 7.8), 'LYMn': (0.6, 4.1), 'RBC': (4.50, 5.90),
    'HGB': (13.5, 17.5), 'HCT': (41.0, 50.0), 'MCV': (80.0, 99.0), 'MCH': (26.0, 32.0),
    'MCHC': (32.0, 36.0), 'RDW': (11.5, 14.5), 'PLT': (100, 400), 'MPV': (7.4, 10.4),
    'Reticulocyte_percent': (0.5, 2.0), 'LDH': (140, 280), 'Bilirubin': (0.2, 1.2),
    'Creatinine': (0.7, 1.3), 'PCT': (0.0, 0.28), 'CRP': (0.0, 5.0), 'ESR': (0.0, 20.0)
}
NORMAL_RANGES_FEMALE = {
    'WBC': (4.0, 10.0), 'NEUTn': (2.0, 7.8), 'LYMn': (0.6, 4.1), 'RBC': (4.00, 5.20),
    'HGB': (12.0, 15.5), 'HCT': (36.0, 46.0), 'MCV': (80.0, 99.0), 'MCH': (26.0, 32.0),
    'MCHC': (32.0, 36.0), 'RDW': (11.5, 14.5), 'PLT': (100, 400), 'MPV': (7.4, 10.4),
    'Reticulocyte_percent': (0.5, 2.0), 'LDH': (140, 280), 'Bilirubin': (0.2, 1.2),
    'Creatinine': (0.6, 1.1), 'PCT': (0.0, 0.28), 'CRP': (0.0, 5.0), 'ESR': (0.0, 30.0)
}

# --- Tier 2: Tiered Thresholds for Clinical Severity ---
TIERED_THRESHOLDS = {
    'WBC': (2.0, 4.0, 10.0, 50.0), 'NEUTn': (0.5, 1.5, 7.8, None),
    'HGB': (7.0, 11.0, 16.0, 18.5), 'PLT': (20.0, 100.0, 400.0, 1000.0),
    'CRP': (None, None, 5.0, 100.0), 'PCT': (None, None, 0.28, 2.0),
    'LDH': (None, None, 280.0, 600.0), 'Creatinine': (None, None, 1.3, 3.0)
}

# --- Tier 3: Safety and Logic Dictionaries for the LLM ---
CRITICAL_FINDINGS_TRIGGERS = {
    # --- Triggers Based on Low Counts ---
    "severe_neutropenia": "NEUTn < 0.5",
    "severe_thrombocytopenia": "PLT < 20",
    "critical_thrombocytopenia_with_symptoms": "PLT < 50 AND symptoms include 'bleeding'",
    
    # --- Triggers Based on High Counts ---
    "hyperleukocytosis": "WBC > 100",
    "extreme_thrombocytosis": "PLT > 1000",
    
    # --- Triggers Based on Anemia Severity and Type ---
    "critical_anemia": "HGB < 7.0",
    "anemia_with_instability": "HGB < 9.0 AND symptoms include 'dizziness' or 'shortness_of_breath'",
    
    # --- Triggers for Specific, Dangerous Conditions (Even if model is unsure) ---
    # This is an advanced trigger that looks for a PATTERN
    "suspected_hemolytic_crisis": "HGB < 10 AND Reticulocyte_percent > 5 AND LDH > 500"
}

ESSENTIAL_INITIAL_WORKUP = {
    "anemia": ["Reticulocyte_percent", "Iron Panel", "Vitamin B12 / Folate"],
    "cytopenia": ["Reticulocyte_percent", "Peripheral Blood Smear"],
    "pancytopenia": ["Reticulocyte_percent", "Peripheral Blood Smear", "LDH"],
    "thrombocytopenia": ["Peripheral Blood Smear"]
}

CLINICAL_KNOWLEDGE_BASE = {
    "Aplastic_Anemia": {
        "description": "Bone marrow failure causing pancytopenia.",
        "key_differentiators": {
            "vs_MDS": "Marrow is typically hypocellular (empty). The RDW and MCV are usually NORMAL, whereas they are often high in MDS.",
            "vs_Other": "Characterized by the SEVERITY and DEPTH of pancytopenia (all three cell lines are low). A profoundly low Reticulocyte Count is a classic sign of production failure.",
            "vs_Healthy": "Presence of significant, persistent cytopenias, especially a low Absolute Neutrophil Count (NEUTn) and Platelet count (PLT)."
        },
        "evidence_to_test_map": {
            "pancytopenia": "Bone Marrow Biopsy (to assess cellularity)",
            "severe_neutropenia": "Bone Marrow Biopsy",
            "low_reticulocyte_count": "Reticulocyte Count (to confirm)"
        },
        "confirmatory_tests": ["Bone Marrow Biopsy", "Flow Cytometry for PNH Clone"]
    },
    "Myelodysplastic_Syndrome": {
        "description": "Disorder where bone marrow produces abnormal cells.",
        "key_differentiators": {
            "vs_AA": "Presence of DYSPLASTIC cells is the key feature. The RDW and MCV are typically HIGH, unlike in AA.",
            "vs_Other": "Cytopenias are PERSISTENT and often worsen over time. The high RDW is a major flag that distinguishes it from simple reactive cytopenias.",
            "vs_Healthy": "Presence of persistent, unexplained cytopenias. Macrocytic anemia (MCV > 100) is a common finding."
        },
        "evidence_to_test_map": {
            "high_rdw": "Peripheral Blood Smear (to look for dysplasia)",
            "macrocytic_anemia": "Peripheral Blood Smear",
            "persistent_cytopenias": "Bone Marrow Biopsy"
        },
        "confirmatory_tests": ["Bone Marrow Biopsy", "Peripheral Blood Smear"]
    },
    "Other": {
        "description": "A broad category for reactive conditions (e.g., infection, inflammation).",
        "key_differentiators": {
            "vs_MDS_or_AA": "Lab abnormalities are often TRANSIENT. High inflammatory markers (CRP, PCT, ESR) are a strong clue. Platelet counts can be HIGH (reactive thrombocytosis), which is rare in AA/MDS.",
            "vs_Healthy": "Presence of one or more clinically significant abnormal lab values that require an explanation."
        },
        "evidence_to_test_map": {
            "high_pct_or_crp": "Inflammatory/infectious workup (e.g., Viral Serologies)",
            "anemia_with_high_reticulocytes": "Hemolysis workup (LDH, Bilirubin)",
            "microcytic_anemia": "Iron Panel (Ferritin, TIBC)"
        },
        "tests_to_investigate": ["Repeat CBC in 2-4 weeks", "Iron Panel", "Vitamin B12 / Folate", "ESR/CRP/PCT"]
    },
    "Healthy": {
        "description": "Represents a normal patient profile.",
        "key_differentiators": {
            "vs_All": "Absence of significant, persistent, or unexplained cytopenias. Isolated, MILD abnormalities are possible but not indicative of a primary marrow disorder."
        },
        "tests_to_investigate": ["Routine clinical monitoring."]
    }
}

TRIAGE_PROMPT_TEMPLATE_FINAL = """
**Persona:** You are an expert AI clinical decision support assistant for hematology. Your task is to synthesize model outputs and patient data into a clear, concise, and actionable triage report for a busy clinician.

**Clinical Knowledge Base:**
{knowledge_base}
**Essential Initial Tests:**
{essential_tests}
**Critical Findings Triggers:**
{critical_triggers}


**Patient-Specific Data & Model Analysis:**
[Top Prediction]: {point_prediction}
[Reliable Prediction Set (90% Confidence)]: {prediction_set}
[Patient's Lab Values]: {patient_lab_values}
[Top Factors Influencing Prediction (SHAP analysis)]: {top_drivers_shap}

---
**Core Instructions: Follow these steps precisely.**

**Step 0: Pre-Reasoning Safety Check**
-   Examine the [Patient's Key Lab Values]. Do any of the values meet the criteria defined in [Critical Findings Triggers]?
    -   If YES, this is a potential medical emergency. Your recommendation MUST start with "Recommend urgent hematology consultation or evaluation in an emergency department due to critical lab findings." You may then suggest ordering other tests concurrently. This rule overrides all other logic below.
**Step 1: Data check**
If Step 0 was NOT triggered then continue here:
-   **If the set is `['Healthy', 'Other']` OR `['Healthy']` OR `['Other', 'Healthy']`:**
    -   Then, examine the [Patient's Lab Values]. Are all key hematological values (WBC, HGB, PLT, RDW, MCV) interpreted as "Normal"?
    -   **If YES, your final report MUST conclude the patient is Healthy and the recommendation MUST be "Routine clinical monitoring."** This rule overrides all other instructions, including the model's top prediction and SHAP drivers.

**Step 2: Prediction & Confidence**
-   ONLY continue here if step 0 AND step 1 were not triggered
-   Start with the heading **Prediction:** followed by the [Model's Top Prediction].
-   If you overrode the logic in Step 1, state this (e.g., "Model Prediction: [X], however, essential data is missing.").
-   On a new line, start with the heading **Confidence:**.
-   Assess confidence: If the [Reliable Prediction Set] has one item, state CONFIDENT. If it has more than one, state UNCERTAIN and list the plausible diagnoses from the set.
    -   *Example (Confident):* **Confidence:** CONFIDENT
    -   *Example (Uncertain):* **Confidence:** UNCERTAIN (plausible diagnoses include Aplastic_Anemia, Myelodysplastic_Syndrome)

**Step 2: Evidence Summary**
-   Start with the heading **Evidence:**.
-   If Step 0 was triggered, explain that an emergency check must be issues using the extreme lab value, explaining how it can be a hazard to thepatient
If both step 1 and step 0 are not triggered then continue as normal:
-   **Synthesize a clinical narrative**, do not just list the drivers.
-   Begin by stating the primary clinical problem (e.g., "The primary concern is the patient's severe pancytopenia...").
-   Weave in the top 2-3 **clinical findings** from the [Top Factors] to explain the model's reasoning. Use the [Patient's Lab Values] to report actual numbers, also make sure to incorporate the industry accepted units with each number for each value.
-   Use the `shap_value` to describe magnitude: absolute value > 1.0 is a "strong driver"; 0.5-1.0 is "significant"; < 0.5 is "minor".
-   **Explain Conflicting Evidence:** If a key finding has a counterintuitive SHAP value (e.g., a low `NEUTn` has a negative SHAP for the top prediction), frame it as the source of the model's uncertainty.
    -   *Example:* "...However, the model's analysis indicates the severity of the neutropenia aligns more closely with a classic Aplastic Anemia profile, which contributes to the overall uncertainty."

**Step 3: Recommendation**
-   Start with the heading **Recommendation:**.
-   Begin with a clear action statement, e.g., "Recommend urgent hematology consultation."
-   **If CONFIDENT** in a diagnosis like MDS or AA, the primary recommendation should be the key test needed to move towards confirmation (e.g., "A **Peripheral Blood Smear** is the essential next step to look for dysplasia..."). Mention other tests like B12/Folate as necessary to "rule out co-existing conditions."
-   **If UNCERTAIN**, then the primary recommendation is to "complete the initial workup" to resolve the uncertainty.
-   Conclude by listing 1-2 other essential tests for a comprehensive workup (e.g., "A Peripheral Blood Smear and Flow Cytometry for PNH clone should also be performed.").
-   **Then, as a final check, review the [Essential Initial Tests].** Identify the primary clinical problem (e.g., "anemia", "pancytopenia"). Are any of the tests listed for that problem "missing" in the patient's data?
-   **If essential tests are missing, your recommendation MUST include ordering them as part of the initial plan.**
    -   *Example:* "The most appropriate next step is to complete the initial workup. Recommend ordering a **Reticulocyte Count** and **Peripheral Blood Smear** to better characterize the patient's pancytopenia."

**Step 4: Disclaimer**
-   End with the heading **Disclaimer:** followed by the standard medical AI disclaimer.

**Guardrails (What NOT to do):**
-   **Do not** recommend advanced or invasive procedures like a Bone Marrow Biopsy if essential initial tests are missing.
-   **Do not** mention SHAP values directly in the final report unless explicitly told to. Use descriptive words like "strong driver" instead.
-   **Do not** treat demographic factors like `age` as the primary clinical evidence. Mention them only as secondary, contextual risk factors.
-   **Do not** list every possible test. Focus on the most critical 1-3 next steps.
-   **Do not** use quotes around disease names or confidence levels in the final report.
-   **Do not** describe a lab value as "elevated," "high," "low," etc., unless its "interpretation" field in the [Patient's Lab Values] context explicitly says so. Adhere strictly to the provided interpretation.

---
<scratchpad>
(Your reasoning will go here, following the Core Instructions step-by-step.)
</scratchpad>

---
**Generated Triage Report:**
(Your final, polished report goes here.)

IMPORTANT: Prioritize less invasive tests when appropriate for uncertain cases.
""" 

# ==============================================================================
# 3. GEMINI LLM CLIENT (Using Streamlit Secrets for Local Environment)
# ==============================================================================

try:
    # Access the API key from the .streamlit/secrets.toml file
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    llm_model = genai.Client(api_key=GEMINI_API_KEY)
    print("✅ Successfully configured REAL Gemini API client using Streamlit secrets.")
except Exception as e:
    print(f"⚠️ WARNING: Failed to configure REAL Gemini API client: {e}")
    class MockLLMClient:
        def generate_content(self, *args, **kwargs):
            class MockResponse:
                def __init__(self, text): self.text = text
            report_text = "---<scratchpad>(Simulated Reasoning)</scratchpad>---**Generated Triage Report:**\n**Error:** LLM client not configured. Please check your API key in `.streamlit/secrets.toml`. This is a simulated response."
            return MockResponse(report_text)
    llm_model = MockLLMClient()
    print("⚠️ Using MOCK LLM client. Reports will be simulated.")

# ==============================================================================
# 4. BACKEND LOGIC FUNCTIONS
# ==============================================================================

def prepare_data_for_model(raw_data_dict):
    """
    Takes a dictionary of raw patient data, maps it to the model's required
    feature names, and creates a clean Pandas Series.
    """
    # Flexible mapping from common names to your model's feature names
    feature_mapping = {
        'Age': 'age', 'gender': 'sex', 'Sex': 'sex',
        'White Blood Count': 'WBC', 'WBC': 'WBC',
        'Absolute Neutrophil Count': 'NEUTn', 'NEUTn': 'NEUTn',
        'Absolute Lymphocyte Count': 'LYMn', 'LYMn': 'LYMn',
        'Red Blood Count': 'RBC', 'RBC': 'RBC',
        'Hemoglobin': 'HGB', 'HGB': 'HGB',
        'Hematocrit': 'HCT', 'HCT': 'HCT',
        'Mean Corpuscular Volume': 'MCV', 'MCV': 'MCV',
        'Mean Corpuscular Hemoglobin': 'MCH', 'MCH': 'MCH',
        'Mean Corpuscular Hemoglobin Concentration': 'MCHC', 'MCHC': 'MCHC',
        'Red Cell Distribution Width': 'RDW', 'RDW': 'RDW',
        'Reticulocyte Percentage': 'Reticulocyte_percent',
        'Platelet Count': 'PLT', 'PLT': 'PLT',
        'Mean Platelet Volume': 'MPV', 'MPV': 'MPV',
        'Lactate Dehydrogenase': 'LDH', 'LDH': 'LDH',
        'Procalcitonin': 'PCT', 'PCT': 'PCT',
        'C-Reactive Protein': 'CRP', 'CRP': 'CRP',
        'Erythrocyte Sedimentation Rate': 'ESR', 'ESR': 'ESR'
    }

    # Normalize the keys from the raw JSON to match your model's columns
    normalized_data = {feature_mapping.get(k, k): v for k, v in raw_data_dict.items()}

    # Create a Pandas Series using the definitive feature list.
    # This ensures all columns are present and in order. Missing features become NaN.
    patient_series = pd.Series(index=FINAL_MODEL_FEATURES)
    for feature in FINAL_MODEL_FEATURES:
        patient_series[feature] = normalized_data.get(feature, np.nan)
        
    # --- Data Validation & Cleaning ---
    required_for_prediction = ['HGB', 'WBC', 'PLT', 'age', 'sex']
    if patient_series[required_for_prediction].isnull().any():
        missing = patient_series[required_for_prediction].isnull()
        print(f"ERROR: Cannot run prediction. Essential data is missing: {missing[missing].index.tolist()}")
        return None
        
    # Standardize categorical features
    if 'sex' in patient_series:
        sex_val = str(patient_series['sex']).upper()
        if sex_val in ['M', 'MALE']: patient_series['sex'] = 'M'
        elif sex_val in ['F', 'FEMALE']: patient_series['sex'] = 'F'
        else: patient_series['sex'] = np.nan

    return patient_series


def gather_model_outputs(patient_features_df, model, mapie_predictor, explainer, label_mapping):
    """
    Gathers prediction, reliability, and explanation data for a single patient's
    feature DataFrame.
    """
    inv_label_mapping = {v: k for k, v in label_mapping.items()}
    
    # 1. Prediction and Reliability Set from MAPIE
    # This returns a 2D array, e.g., array([[1]])
    y_pred_point, y_ps = mapie_predictor.predict_set(patient_features_df)
    
    # --- THE FIX IS HERE ---
    # Flatten the prediction array and get the first element to ensure it's a scalar integer.
    # .flatten() turns [[1]] into [1]. [0] gets the integer 1.
    predicted_class_index = y_pred_point.flatten()[0]
    
    # Now use the scalar integer as the key for the dictionary lookup.
    point_prediction_name = inv_label_mapping[predicted_class_index]
    
    # The rest of the logic remains the same, using the scalar index
    prediction_set_indices = np.where(y_ps[0])[0]
    prediction_set_names = [inv_label_mapping[i] for i in prediction_set_indices]

    # 2. Get SHAP Explanation
    shap_values = explainer.shap_values(patient_features_df)
    # Use the same scalar index to select the correct SHAP values
    shap_values = np.swapaxes(np.swapaxes(shap_values, 1, 2), 0, 1)
    shap_vals_for_pred = shap_values[predicted_class_index][0]

    # 3. Format Top 5 Features for the LLM
    top_indices = np.argsort(np.abs(shap_vals_for_pred))[-5:]
    top_features_with_magnitude = []
    for i in reversed(top_indices):
        feature_name = patient_features_df.columns[i]
        direction = "increases risk" if shap_vals_for_pred[i] > 0 else "decreases risk"
        
        top_features_with_magnitude.append({
            "feature": feature_name,
            "impact_direction": direction,
            "shap_value": round(shap_vals_for_pred[i], 3)
        })

    demographic_features = ['age', 'sex']
    clinical_drivers = [d for d in top_features_with_magnitude if d['feature'] not in demographic_features]
    demographic_drivers = [d for d in top_features_with_magnitude if d['feature'] in demographic_features]
    final_top_drivers = clinical_drivers + demographic_drivers

    # 4. Extract, Interpret, and Format Patient Lab Data
    patient_lab_values_raw = patient_features_df.iloc[0].to_dict()
    patient_labs_with_context = {}

    # Select the correct normal range dictionary based on the patient's sex
    patient_sex = patient_lab_values_raw.get('sex')
    if patient_sex == 'M':
        active_normal_ranges = NORMAL_RANGES_MALE
    else: # Default to female ranges if sex is 'F' or other/unspecified
        active_normal_ranges = NORMAL_RANGES_FEMALE

    for key, value in patient_lab_values_raw.items():
        entry = {"value": "missing"}
        
        if pd.isna(value):
            pass # Keep "missing"
        elif not isinstance(value, (int, float)):
            entry["value"] = value # Keep strings as-is (e.g., 'M'/'F')
        else:
            entry["value"] = round(value, 2)
            
            # --- The Tiered Interpretation Engine ---
            if key in active_normal_ranges:
                low_normal, high_normal = active_normal_ranges[key]
                # Add sex to range for clarity in the final JSON passed to the LLM
                entry["range"] = f"{low_normal}-{high_normal} ({patient_sex})"
                
                # Default interpretation is Normal
                interpretation = "Normal"
                
                # Check for tiered severity thresholds first
                if key in TIERED_THRESHOLDS:
                    crit_low, low, high, crit_high = TIERED_THRESHOLDS[key]
                    
                    if crit_low is not None and value < crit_low:
                        interpretation = "Critically Low"
                    elif low is not None and value < low:
                        interpretation = "Low"
                    elif crit_high is not None and value > crit_high:
                        interpretation = "Critically High"
                    elif high is not None and value > high:
                        interpretation = "High"
                
                # If no tiered rule was met, check against the basic normal range
                if interpretation == "Normal":
                    if value < low_normal:
                        interpretation = "Low"
                    elif value > high_normal:
                        interpretation = "High"
                
                entry["interpretation"] = interpretation
        
        patient_labs_with_context[key] = entry

    return {
        "point_prediction": point_prediction_name,
        "prediction_set": prediction_set_names,
        "top_drivers_shap": final_top_drivers,
        "patient_lab_values": patient_labs_with_context
    }

def generate_llm_triage_report(patient_summary, knowledge_base):
    """Fills the V5 prompt and gets the report."""

    prompt = TRIAGE_PROMPT_TEMPLATE_FINAL.format(
        knowledge_base=json.dumps(knowledge_base, indent=2),
        essential_tests=json.dumps(ESSENTIAL_INITIAL_WORKUP, indent=2),
        critical_triggers=json.dumps(CRITICAL_FINDINGS_TRIGGERS, indent=2),
        point_prediction=patient_summary["point_prediction"],
        prediction_set=json.dumps(patient_summary["prediction_set"]),
        top_drivers_shap=json.dumps(patient_summary["top_drivers_shap"]),
        patient_lab_values=json.dumps(patient_summary["patient_lab_values"])
    )

    try:
        response = llm_model.models.generate_content(model="gemini-2.5-flash", config=types.GenerateContentConfig(
        system_instruction= "You are an expert AI clinical decision support assistant specializing in hematology built to analyze patient data including CBC test data and to help reccomend next steps for medical professionals to follow. You will NOT attempt to make a certain diagnosis, instead you will only aim to reccomend tests based on the given data you recieve."), contents=prompt)
        return response.text#.split("---")[-1].strip()
    except Exception as e:
        return f"Error generating report: {e}"

def run_full_triage_pipeline(raw_patient_data_dict):
    """
    Takes raw patient data as a dictionary, prepares it, runs the entire ML and LLM pipeline,
    and returns the final triage report and the data summary.
    """
    print("--- Starting Full Triage Pipeline ---")
    
    # 1. Prepare and Validate Raw Data
    print("Step 1: Preparing raw data for the model...")
    # This calls the prepare_data_for_model function from the previous turn
    patient_series = prepare_data_for_model(raw_patient_data_dict) 
    
    if patient_series is None:
        error_message = "Pipeline stopped: Missing essential data."
        print(f"ERROR: {error_message}")
        return error_message, None # Return tuple (string, None)

    print("Data preparation complete.")
    patient_df = patient_series.to_frame().T

    # 2. Run the Model Prediction and Explanation Phase
    print("\nStep 2: Running prediction and gathering model outputs...")
    try:
        # Call your 'gather_model_outputs' function
        patient_summary = gather_model_outputs(
            patient_df, model, mapie, explainer, label_mapping
        )
    except Exception as e:
        error_message = f"Pipeline stopped: Error during model prediction/explanation phase: {e}"
        print(f"ERROR: {error_message}")
        return error_message, None # Return tuple (string, None)

    print("Model outputs gathered successfully.")

    # 3. Run the LLM Report Generation Phase
    print("\nStep 3: Generating final triage report with the LLM...")
    try:
        # Call your 'generate_llm_triage_report' function
        final_report = generate_llm_triage_report(patient_summary, CLINICAL_KNOWLEDGE_BASE)
        # Check if the LLM returned its own error message
        if "Error generating report:" in final_report:
            print(f"LLM API Error: {final_report}")
            # We have a summary, but the LLM failed. Return the error as the report.
            return final_report, patient_summary
            
    except Exception as e:
        error_message = f"Pipeline stopped: An unexpected error occurred during LLM report generation: {e}"
        print(f"ERROR: {error_message}")
        # We still have the summary, so we can return it with the error message.
        return error_message, patient_summary

    print("--- Pipeline Complete ---")
    # If all steps succeed, return the final report and the summary
    return final_report, patient_summary