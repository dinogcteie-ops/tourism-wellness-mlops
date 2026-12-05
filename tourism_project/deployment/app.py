"""
Streamlit front end for the "Visit with Us" Wellness Tourism Package model.

The trained pipeline (preprocessing + XGBoost) is committed to this folder by the
GitHub Actions workflow. The app collects a customer's details, puts them into a
one-row DataFrame with the same columns used in training, and shows how likely the
customer is to buy the package.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_tourism_model_v1.joblib"
METRICS_PATH = APP_DIR / "model_metrics.json"

st.set_page_config(page_title="Wellness Tourism Package Predictor", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}


if not MODEL_PATH.exists():
    st.error(f"Model file not found at {MODEL_PATH}. Run the GitHub Actions pipeline first.")
    st.stop()

model = load_model()
info = load_metrics()
threshold = float(info.get("classification_threshold", 0.5))

# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("About the model")
    st.write("XGBoost classifier inside a scikit-learn pipeline, tuned with "
             "GridSearchCV and tracked with MLflow. Trained and committed by the "
             "GitHub Actions MLOps pipeline.")
    if info:
        m = info.get("metrics", {})
        st.metric("Test recall (buyers found)", f"{m.get('test_recall', 0):.1%}")
        st.metric("Test precision", f"{m.get('test_precision', 0):.1%}")
        st.metric("Test ROC-AUC", f"{m.get('test_roc_auc', 0):.3f}")
        st.caption(f"Trained: {info.get('trained_at_utc', 'n/a')} UTC")
        st.caption(f"Decision threshold: {threshold:.2f}")

# ---------------------------------------------------------------- Inputs
st.title("Wellness Tourism Package - Purchase Predictor")
st.write("Enter a customer's profile and sales-interaction details to estimate whether "
         "they will buy the new **Wellness Tourism Package** before the sales team contacts them.")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer profile")
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        monthly_income = st.number_input("Gross monthly income", min_value=1000.0, max_value=200000.0,
                                         value=23000.0, step=500.0)

    with col2:
        st.subheader("Travel profile")
        city_tier = st.selectbox("City tier (1 = most developed)", [1, 2, 3])
        persons_visiting = st.number_input("Number of people visiting", min_value=1, max_value=10, value=3)
        children_visiting = st.number_input("Children under 5 visiting", min_value=0, max_value=10, value=1)
        number_of_trips = st.number_input("Average trips per year", min_value=0, max_value=30, value=3)
        property_star = st.selectbox("Preferred hotel rating (stars)", [3, 4, 5])
        passport = st.radio("Holds a valid passport?", ["No", "Yes"], horizontal=True)
        own_car = st.radio("Owns a car?", ["No", "Yes"], horizontal=True)

    with col3:
        st.subheader("Sales interaction")
        type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
        product_pitched = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        duration_of_pitch = st.number_input("Duration of pitch (minutes)", min_value=1, max_value=180, value=15)
        number_of_followups = st.number_input("Number of follow-ups", min_value=0, max_value=10, value=4)
        pitch_satisfaction = st.slider("Pitch satisfaction score", min_value=1, max_value=5, value=3)

    submitted = st.form_submit_button("Predict purchase likelihood", type="primary")

# Collect the inputs into a one-row DataFrame with the training column names
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": persons_visiting,
    "NumberOfFollowups": number_of_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": number_of_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_satisfaction,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": children_visiting,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

# ---------------------------------------------------------------- Prediction
if submitted:
    probability = float(model.predict_proba(input_df)[0, 1])
    will_buy = probability >= threshold

    st.divider()
    left, right = st.columns([1, 2])
    left.metric("Purchase probability", f"{probability:.1%}")
    if will_buy:
        right.success("**Likely to purchase** the Wellness Tourism Package - "
                      "prioritise this customer for outreach.")
    else:
        right.warning("**Unlikely to purchase** - consider a lower-cost nurture channel "
                      "instead of a direct sales call.")
    st.progress(probability)

with st.expander("Customer data sent to the model"):
    st.dataframe(input_df, hide_index=True, use_container_width=True)
