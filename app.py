# =====================================================
# AI-Based Early Disease Detection System (Full Version)
# Author: Alfaz | Project: Early Disease Detection
# =====================================================

import streamlit as st
st.set_page_config(page_title="AI Early Disease Detection", layout="wide")

import os
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from fpdf import FPDF
import warnings
warnings.filterwarnings("ignore")

# =====================================================
# 1. DATA CREATION
# =====================================================
@st.cache_data
def create_dataset():
    np.random.seed(42)
    num_samples = 2000
    disease_types = ['Healthy', 'Heart Disease', 'Diabetes', 'Kidney Disease', 'Liver Disease']

    data = {
        'Age': np.random.randint(20, 80, num_samples),
        'Gender': np.random.choice(['Male', 'Female'], num_samples),
        'BP': np.random.randint(90, 180, num_samples),
        'Glucose': np.random.randint(70, 200, num_samples),
        'Cholesterol': np.random.randint(100, 300, num_samples),
        'BMI': np.round(np.random.uniform(18, 35, num_samples), 2),
        'HeartRate': np.random.randint(60, 120, num_samples),
        'Creatinine': np.round(np.random.uniform(0.5, 2.0, num_samples), 2),
        'ALT': np.random.randint(10, 90, num_samples),
        'AST': np.random.randint(10, 90, num_samples),
        'Albumin': np.round(np.random.uniform(3.0, 5.5, num_samples), 2),
        'Disease_Type': np.random.choice(disease_types, num_samples, p=[0.45, 0.2, 0.15, 0.1, 0.1])
    }
    return pd.DataFrame(data)

df = create_dataset()

# =====================================================
# 2. PREPROCESSING
# =====================================================
@st.cache_resource
def preprocess_data(df):
    le = LabelEncoder()
    df_enc = df.copy()
    df_enc['Gender'] = le.fit_transform(df_enc['Gender'])
    le_label = LabelEncoder()
    df_enc['Disease_Label'] = le_label.fit_transform(df_enc['Disease_Type'])
    X = df_enc.drop(['Disease_Type', 'Disease_Label'], axis=1)
    y = df_enc['Disease_Label']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler, le_label, X.columns, df_enc

X_scaled, y, SCALER, LE, FEATURES, df_proc = preprocess_data(df)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# =====================================================
# 3. MODEL TRAIN / LOAD
# =====================================================
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
rf_path = os.path.join(MODEL_DIR, "rf_model.pkl")
dnn_path = os.path.join(MODEL_DIR, "dnn_model.h5")

@st.cache_resource
def load_or_train_models():
    if os.path.exists(rf_path) and os.path.exists(dnn_path):
        rf = joblib.load(rf_path)
        dnn = load_model(dnn_path)
        trained = True
    else:
        rf = RandomForestClassifier(n_estimators=200, random_state=42)
        rf.fit(X_train, y_train)
        joblib.dump(rf, rf_path)

        num_classes = len(np.unique(y))
        dnn = Sequential([
            Dense(128, activation='relu', input_dim=X_train.shape[1]),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(num_classes, activation='softmax')
        ])
        dnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        dnn.fit(X_train, y_train, epochs=25, batch_size=32, verbose=0)
        dnn.save(dnn_path)
        trained = False
    return rf, dnn, trained

RF, DNN, trained = load_or_train_models()
st.sidebar.success("✅ Models loaded" if trained else "⚙️ Models trained and saved")

# =====================================================
# 4. SHAP EXPLAINER (robust + cache-safe)
# =====================================================
def prepare_shap_explainer(_model):
    """Avoid Streamlit hashing errors by not using caching on SHAP objects."""
    try:
        explainer = shap.TreeExplainer(_model)
        return explainer
    except Exception as e:
        st.warning(f"⚠️ SHAP explainer initialization failed: {e}")
        return None

EXPLAINER = prepare_shap_explainer(RF)

def get_shap_bar_plot(inp_scaled, feature_names):
    """Generate SHAP feature importance bar chart for the given input."""
    try:
        if EXPLAINER is None:
            return None
        shap_values = EXPLAINER.shap_values(inp_scaled)
        if isinstance(shap_values, list):
            pred_class = np.argmax(RF.predict_proba(inp_scaled), axis=1)[0]
            sv = shap_values[pred_class][0]
        else:
            sv = shap_values[0]
        feat_series = pd.Series(sv, index=feature_names).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        feat_series[:10].plot.bar(ax=ax, color='lightcoral')
        ax.set_title("Top SHAP Feature Contributions")
        ax.set_ylabel("SHAP Value")
        plt.tight_layout()
        return fig
    except Exception as e:
        st.warning(f"SHAP visualization error: {e}")
        return None

# =====================================================
# 5. DISEASE ADVICE
# =====================================================
disease_advice = {
    "Healthy": "You are healthy. Maintain a balanced diet, regular exercise, avoid smoking/alcohol, and do yearly health screenings.",
    "Heart Disease": "Possible cardiac risk detected. Reduce salt and cholesterol intake, monitor BP, and consult a cardiologist regularly.",
    "Diabetes": "Elevated glucose risk. Limit sugar and processed foods, maintain healthy BMI, exercise daily, and monitor HbA1c regularly.",
    "Kidney Disease": "Potential renal irregularities detected. Stay hydrated, limit salt/protein intake, and monitor serum creatinine and urea.",
    "Liver Disease": "Possible liver dysfunction. Avoid alcohol and fatty foods, take plenty of water, and get LFTs periodically."
}

# =====================================================
# 6. STREAMLIT UI
# =====================================================
st.title("🧠 AI-Based Early Disease Detection System")
st.markdown("Provide your health vitals to assess potential early disease risks using AI-powered analysis.")

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 20, 80, 35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    bp = st.slider("Blood Pressure (mmHg)", 90, 180, 120)
    glucose = st.slider("Glucose (mg/dL)", 70, 200, 100)
    cholesterol = st.slider("Cholesterol (mg/dL)", 100, 300, 180)
with col2:
    bmi = st.slider("BMI", 18.0, 35.0, 24.5)
    hr = st.slider("Heart Rate (bpm)", 60, 120, 80)
    creatinine = st.slider("Creatinine (mg/dL)", 0.5, 2.0, 1.0)
    alt = st.slider("ALT (U/L)", 10, 90, 35)
    ast = st.slider("AST (U/L)", 10, 90, 30)
    albumin = st.slider("Albumin (g/dL)", 3.0, 5.5, 4.5)

if st.button("🔍 Predict Disease"):
    inp_df = pd.DataFrame([[age, 1 if gender == "Male" else 0, bp, glucose, cholesterol,
                            bmi, hr, creatinine, alt, ast, albumin]], columns=FEATURES)
    inp_scaled = SCALER.transform(inp_df)

    rf_pred = RF.predict_proba(inp_scaled)
    dnn_pred = DNN.predict(inp_scaled)
    hybrid_pred = (0.6 * dnn_pred) + (0.4 * rf_pred)
    predicted_label = int(np.argmax(hybrid_pred))
    disease = LE.inverse_transform([predicted_label])[0]
    prob_dict = dict(zip(LE.classes_, hybrid_pred[0]))

    # --------------------------
    # Visualization
    # --------------------------
    st.subheader(f"🩺 Predicted Disease: **{disease}**")
    st.progress(int(max(hybrid_pred[0]) * 100))
    st.write(f"Confidence: **{max(hybrid_pred[0]) * 100:.2f}%**")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=list(prob_dict.keys()), y=list(prob_dict.values()), ax=ax, palette="coolwarm")
    plt.title("Disease Probability Distribution")
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # SHAP visualization
    st.subheader("🔍 Feature Importance (SHAP Values)")
    shap_fig = get_shap_bar_plot(inp_scaled, FEATURES)
    if shap_fig is not None:
        st.pyplot(shap_fig)
    else:
        st.info("⚠️ SHAP visualization unavailable (explainer error or incompatible SHAP version).")

    # --------------------------
    # PDF Health Report
    # --------------------------
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, "AI-Based Early Disease Detection Report", ln=True, align='C')

    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, f"Predicted Disease: {disease}", ln=True)
    pdf.cell(200, 10, f"Confidence: {max(hybrid_pred[0])*100:.2f}%", ln=True)
    pdf.cell(200, 10, "Personalized Health Advice:", ln=True)
    pdf.multi_cell(0, 8, disease_advice[disease])

    pdf.ln(8)
    pdf.cell(200, 10, "Detailed Disease Probability (%):", ln=True)
    for d, p in prob_dict.items():
        pdf.cell(200, 8, f"{d}: {p*100:.2f}%", ln=True)

    pdf.ln(8)
    pdf.cell(200, 10, "Your Health Parameters:", ln=True)
    for col, val in inp_df.iloc[0].items():
        pdf.cell(200, 8, f"{col}: {val}", ln=True)

    # Add SHAP Figure
    if shap_fig is not None:
        buf = io.BytesIO()
        shap_fig.savefig(buf, format='png')
        buf.seek(0)
        pdf.add_page()
        pdf.image(buf, x=10, w=190)
        buf.close()

    pdf_file = "Health_Report.pdf"
    pdf.output(pdf_file)
    with open(pdf_file, "rb") as f:
        st.download_button("📥 Download Detailed Health Report", f, file_name=pdf_file)
