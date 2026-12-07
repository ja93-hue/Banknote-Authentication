import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Page configuration

st.set_page_config(
    page_title="NoteGuard AI",
    page_icon="💵",
    layout="wide"
)

# 2. Load existing model

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# 3. Recreate scaler using original notebook code

@st.cache_resource
def load_scaler():

    df = pd.read_csv("data/data.txt", header=None)

    df.columns = [
        "variance", "skewness",
        "curtosis", "entropy", "class"
    ]

    X = df.drop("class", axis=1).values
    y = df["class"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    return scaler

scaler = load_scaler()

# 4. Custom CSS

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #020617, #0f292d);
    color: white;
}

[data-testid="stSidebar"] {
    background: #0b1220;
}

.hero {
    background: linear-gradient(120deg, #064e3b, #0f172a);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #10b981;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 45px;
    color: white;
    margin: 0;
}

.hero p {
    color: #a7f3d0;
    font-size: 18px;
}

[data-testid="stMetric"] {
    background: #172338;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
}

[data-testid="stMetricValue"] {
    color: #5eead4;
}

.stButton > button {
    background: linear-gradient(90deg, #059669, #0d9488);
    color: white;
    font-size: 18px;
    font-weight: bold;
    border-radius: 12px;
    border: none;
    padding: 15px;
    width: 100%;
}

.stButton > button:hover {
    background: #047857;
    color: white;
}

.genuine {
    background: #052e26;
    border: 2px solid #34d399;
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    color: #34d399;
}

.counterfeit {
    background: #450a0a;
    border: 2px solid #f87171;
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    color: #f87171;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 30px;
}

</style>
""", unsafe_allow_html=True)

# 5. Sidebar

with st.sidebar:

    st.title("🛡️ NoteGuard AI")

    st.caption("Banknote Authentication System")

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm:** K-Nearest Neighbors")
    st.write(f"**Neighbours:** {model.n_neighbors}")
    st.write("**Framework:** Scikit-learn")
    st.write("**Scaling:** StandardScaler")
    st.write("**Problem:** Binary Classification")

    st.divider()

    st.subheader("How it works")

    st.write("""
    1. Enter banknote features.
    2. Standardize the input.
    3. Apply the trained KNN model.
    4. Display authentication results.
    """)

    st.success("Model successfully loaded")

# 6. Header

st.markdown("""
<div class="hero">
    <h1>💵 NoteGuard AI</h1>
    <p>Intelligent Banknote Authentication System</p>
    Detect potentially counterfeit currency using
    the power of Machine Learning.
</div>
""", unsafe_allow_html=True)

# 7. Metric cards

c1, c2, c3, c4 = st.columns(4)

c1.metric("Algorithm", "KNN")
c2.metric("Neighbours", model.n_neighbors)
c3.metric("Features", 4)
c4.metric("Classes", 2)

st.divider()

# 8. Input features

st.subheader("🔬 Banknote Feature Analysis")

st.caption("Enter the numerical features of the banknote.")

col1, col2 = st.columns(2)

with col1:

    variance = st.number_input(
        "Variance",
        value=3.6216,
        format="%.4f",
        step=0.01
    )

    curtosis = st.number_input(
        "Curtosis",
        value=-2.8073,
        format="%.4f",
        step=0.01
    )

with col2:

    skewness = st.number_input(
        "Skewness",
        value=8.6661,
        format="%.4f",
        step=0.01
    )

    entropy = st.number_input(
        "Entropy",
        value=-0.4469,
        format="%.4f",
        step=0.01
    )

# 9. Prediction

if st.button("🔍 Authenticate Banknote"):

    input_data = np.array([[
        variance,
        skewness,
        curtosis,
        entropy
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    probabilities = model.predict_proba(input_scaled)[0]

    confidence = float(np.max(probabilities))

    st.divider()

    st.subheader("🛡️ Authentication Result")

    result_col, confidence_col = st.columns([2, 1])

    with result_col:

        if prediction == 0:

            st.markdown("""
            <div class="genuine">
                <h1>✅ GENUINE</h1>
                <h3>Authentic Banknote Predicted</h3>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="counterfeit">
                <h1>⚠️ COUNTERFEIT</h1>
                <h3>Suspicious Banknote Detected</h3>
            </div>
            """, unsafe_allow_html=True)

    with confidence_col:

        st.metric(
            "Prediction Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.progress(confidence)

        labels = {0: "Genuine", 1: "Counterfeit"}

        for cls, prob in zip(model.classes_, probabilities):

            st.write(
                f"{labels[int(cls)]}: {prob * 100:.2f}%"
            )

            st.progress(float(prob))

    # 10. Feature visualization

    st.divider()

    st.subheader("📊 Feature Analytics")

    feature_df = pd.DataFrame({

        "Feature": [
            "Variance",
            "Skewness",
            "Curtosis",
            "Entropy"
        ],

        "Original Value": input_data[0],

        "Scaled Value": input_scaled[0]

    })

    chart_col, table_col = st.columns(2)

    with chart_col:

        st.write("**Standardized Feature Distribution**")

        st.bar_chart(
            feature_df.set_index("Feature")["Scaled Value"],
            color="#14b8a6"
        )

    with table_col:

        st.write("**Feature Summary**")

        st.dataframe(
            feature_df.round(4),
            hide_index=True
        )

    st.caption(
        "Model predictions are not a guarantee "
        "of currency authenticity."
    )

# 11. Footer

st.markdown("""
<div class="footer">
    NoteGuard AI | Banknote Authentication Project
    <br>
    Built with Python, Streamlit and Scikit-learn
</div>
""", unsafe_allow_html=True)