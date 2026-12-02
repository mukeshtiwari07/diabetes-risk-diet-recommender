"""
Diabetes Risk & Diet Guide  (Streamlit)

Run:   streamlit run app.py
Needs: diet_recommendation_dataset_1000.csv in the same folder as this file.

Educational tool - NOT a medical device and NOT a substitute for professional advice.
"""
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Diabetes Risk & Diet Guide", page_icon="🩺", layout="wide")

# --------------------------------------------------------------------------- settings
DATA_FILE = Path(__file__).parent / "diet_recommendation_dataset_1000.csv"
FEATURES = ["Age", "Gender", "Height_cm", "Weight_kg", "BMI",
            "Activity_Level", "Sugar_Level", "Cholesterol", "Goal"]
TARGET = "Diet"
SEED = 42

GENDER_LABELS = {0: "Female", 1: "Male"}
ACTIVITY_LABELS = {0: "None - rarely exercise", 1: "Moderate - light exercise a few days a week",
                   2: "High - regular, vigorous exercise"}
# ASSUMPTION: the dataset only stores Goal as 0/1/2. Edit these to match your data dictionary.
GOAL_LABELS = {0: "Lose weight", 1: "Maintain weight", 2: "Gain weight"}

DIET_INFO = {
    "Diabetic": ("Keeps blood sugar steady with slow-digesting carbohydrates and plenty of fibre.",
                 "Vegetables, whole grains, beans and lentils, nuts, lean protein, unsweetened curd.",
                 "Sugary drinks, sweets, white bread and rice, fruit juice, packaged snacks."),
    "Heart Healthy": ("Protects your heart by lowering cholesterol and salt while using healthy fats.",
                      "Oats, fruits, vegetables, fish, olive or mustard oil, nuts, beans.",
                      "Fried food, processed meat, butter/ghee in excess, very salty foods."),
    "Low Carb": ("Cuts back on starchy and sugary foods to help weight and sugar control.",
                 "Eggs, fish, chicken, paneer, leafy greens, cauliflower, nuts, seeds.",
                 "Bread, pasta, white rice, potatoes, sweets and sugary drinks."),
    "High Protein": ("Builds and maintains muscle and keeps you full with protein at every meal.",
                     "Lean meat, fish, eggs, Greek yogurt, paneer/tofu, lentils, whole grains.",
                     "Fried protein foods and sugary protein bars."),
    "Balanced": ("A healthy mix of carbohydrates, protein and fats to maintain your weight.",
                 "Whole grains, vegetables, fruit, lean protein, dairy, healthy oils.",
                 "Ultra-processed foods, extra sugar and salt."),
}

# --------------------------------------------------------------------------- data & model
def load_dataframe():
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE)
    st.error("Dataset not found. Put `diet_recommendation_dataset_1000.csv` in the same folder as `app.py`, "
             "or upload it below.")
    up = st.file_uploader("Upload diet_recommendation_dataset_1000.csv", type="csv")
    return pd.read_csv(up) if up is not None else None


@st.cache_resource(show_spinner="Getting things ready (first load only)...")
def train(_df: pd.DataFrame, data_key: int):
    """Pick the best of three models by 5-fold CV (macro-F1), then fit it on all data."""
    X, y = _df[FEATURES], _df[TARGET]
    candidates = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = {n: cross_val_score(m, X, y, cv=cv, scoring="f1_macro").mean() for n, m in candidates.items()}
    best = max(scores, key=scores.get)
    return clone(candidates[best]).fit(X, y)


# --------------------------------------------------------------------------- health logic
def bmi_status(bmi):
    if bmi < 18.5: return "Underweight"
    if bmi < 25: return "Healthy weight"
    if bmi < 30: return "Overweight"
    return "Obese range"


def sugar_status(mg_dl):
    if mg_dl < 100: return "Normal"
    if mg_dl < 126: return "Prediabetes range"
    return "Diabetes range"


def chol_status(c):
    if c < 200: return "Desirable"
    if c < 240: return "Borderline high"
    return "High"


def assess_risk(age, bmi, activity, sugar, chol, p_diab):
    """Returns (level, reasons). sugar=None when the user has no blood sugar reading."""
    reasons = []
    if age >= 45: reasons.append("You are 45 or older, which raises diabetes risk.")
    if bmi >= 25: reasons.append(f"Your BMI is {bmi:.1f} ({bmi_status(bmi).lower()}).")
    if activity == 0: reasons.append("You get little or no regular exercise.")
    if chol >= 240: reasons.append(f"Your cholesterol is high ({chol:.0f} mg/dL).")
    if sugar is not None and sugar >= 100:
        reasons.append(f"Your blood sugar ({sugar:.0f} mg/dL) is above the normal fasting level.")

    if sugar is None:                      # no reading: judge from lifestyle factors only
        level = "Moderate" if len(reasons) >= 3 else "Low"
    elif sugar >= 126 or p_diab >= 0.60:
        level = "High"
    elif sugar >= 100 or p_diab >= 0.30 or len(reasons) >= 3:
        level = "Moderate"
    else:
        level = "Low"
    return level, reasons


NEXT_STEPS = {
    "High": ["Book an appointment with a doctor soon for a fasting glucose or HbA1c test.",
             "Do not start or stop any medicine on your own.",
             "Meanwhile, cut sugary drinks and sweets and choose high-fibre meals.",
             "Walk or do light exercise for about 30 minutes most days, if your doctor allows."],
    "Moderate": ["Get a fasting glucose or HbA1c test at your next check-up (within the next few weeks).",
                 "Reduce sugary drinks, sweets and refined carbohydrates.",
                 "Aim for about 150 minutes of exercise per week (e.g. 30 minutes, 5 days).",
                 "If you are overweight, even a 5% weight loss helps."],
    "Low": ["Keep up your healthy habits.",
            "Stay active and keep a balanced diet.",
            "Get your blood sugar checked regularly, as your doctor advises."],
}


def make_report(res):
    lines = ["DIABETES RISK & DIET REPORT", f"Generated: {datetime.now():%Y-%m-%d %H:%M}", "", "YOUR DETAILS"]
    lines += [f"  {k}: {v}" for k, v in res["inputs"].items()]
    lines += ["", f"Diabetes risk: {res['level']}",
              f"BMI: {res['bmi']:.1f} ({bmi_status(res['bmi'])})",
              f"Recommended diet: {res['diet']}", "", "Why:"]
    lines += [f"  - {r}" for r in res["reasons"]] or ["  - No major risk factors from the values entered."]
    lines += ["", "Next steps:"] + [f"  - {s}" for s in NEXT_STEPS[res["level"]]]
    lines += ["", "DISCLAIMER: general information only, not a diagnosis. Please consult a doctor."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- page
st.title("🩺 Diabetes Risk & Diet Guide")
st.write("Answer a few quick questions to get a **diabetes risk check** and a **diet suggestion** made for you. "
         "It takes about a minute.")

with st.sidebar:
    st.header("How to use")
    st.markdown("1. Fill in your details\n2. Press **Get my result**\n3. Read your result and next steps")
    st.info("Nothing you enter is saved by this app.")
    st.caption("This is a screening aid, not a diagnosis. Only a doctor can diagnose diabetes.")

df = load_dataframe()
if df is None:
    st.stop()
if any(c not in df.columns for c in FEATURES + [TARGET]):
    st.error("The dataset is missing required columns.")
    st.stop()

model = train(df, int(pd.util.hash_pandas_object(df).sum() % (2**31)))
classes = list(model.classes_)

# ---- inputs
st.subheader("1. Your details")
unit = st.radio("Blood sugar unit on your lab report", ["mg/dL", "mmol/L"], horizontal=True,
                help="Most Indian lab reports use mg/dL. mmol/L is used in the UK, Canada and some other countries.")

with st.form("details"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", 10, 100, 35)
        gender = st.selectbox("Gender", list(GENDER_LABELS), format_func=GENDER_LABELS.get)
        goal = st.selectbox("Your health goal", list(GOAL_LABELS), format_func=GOAL_LABELS.get, index=1)
    with c2:
        height = st.number_input("Height (cm)", 100, 230, 165)
        weight = st.number_input("Weight (kg)", 25, 250, 70)
        activity = st.selectbox("How active are you?", list(ACTIVITY_LABELS),
                                format_func=ACTIVITY_LABELS.get, index=1)
    with c3:
        if unit == "mg/dL":
            sugar_val = st.number_input("Fasting blood sugar (mg/dL)", 40.0, 500.0, 95.0, step=1.0,
                                        help="Sugar level after at least 8 hours without food.")
        else:
            sugar_val = st.number_input("Fasting blood sugar (mmol/L)", 2.0, 28.0, 5.3, step=0.1,
                                        help="Sugar level after at least 8 hours without food.")
        chol = st.number_input("Total cholesterol (mg/dL)", 80, 450, 190,
                               help="From a lipid profile blood test.")
        st.caption("Don't have these numbers? Tick below.")
        no_sugar = st.checkbox("I don't know my blood sugar")
        no_chol = st.checkbox("I don't know my cholesterol")
    submitted = st.form_submit_button("Get my result", type="primary")

if submitted:
    bmi = round(weight / (height / 100) ** 2, 1)
    sugar_known = not no_sugar
    sugar_mg = sugar_val * (18.0 if unit == "mmol/L" else 1.0)
    sugar_used = sugar_mg if sugar_known else float(df["Sugar_Level"].median())
    chol_used = float(chol) if not no_chol else float(df["Cholesterol"].median())

    row = pd.DataFrame([[age, gender, height, weight, bmi, activity, sugar_used, chol_used, goal]],
                       columns=FEATURES)
    proba = pd.Series(model.predict_proba(row)[0], index=classes).sort_values(ascending=False)
    p_diab = float(proba.get("Diabetic", 0.0))
    if not sugar_known and "Diabetic" in proba.index:
        # without a real sugar reading, don't recommend a diabetic diet
        proba = proba.drop("Diabetic")
        proba = (proba / proba.sum()).sort_values(ascending=False)
    level, reasons = assess_risk(age, bmi, activity, sugar_mg if sugar_known else None,
                                 chol_used if not no_chol else 0, p_diab)

    out_of_range = [lbl for lbl, col in [("age", "Age"), ("height", "Height_cm"), ("weight", "Weight_kg"),
                                         ("blood sugar", "Sugar_Level"), ("cholesterol", "Cholesterol")]
                    if not df[col].min() <= row.loc[0, col] <= df[col].max()]
    st.session_state["res"] = dict(
        inputs={"Age": age, "Gender": GENDER_LABELS[gender], "Height (cm)": height, "Weight (kg)": weight,
                "Activity": ACTIVITY_LABELS[activity], "Goal": GOAL_LABELS[goal],
                "Fasting blood sugar (mg/dL)": round(sugar_mg, 1) if sugar_known else "not provided",
                "Cholesterol (mg/dL)": chol if not no_chol else "not provided"},
        bmi=bmi, diet=proba.index[0], proba=proba, level=level, reasons=reasons,
        sugar=sugar_mg if sugar_known else None, chol=chol if not no_chol else None,
        out_of_range=out_of_range)

# ---- results
res = st.session_state.get("res")
if res:
    st.divider()
    st.subheader("2. Your result")

    if res["out_of_range"]:
        st.warning("Some values (" + ", ".join(res["out_of_range"]) + ") are unusual compared with the data this "
                   "tool learned from, so the result may be less reliable.")
    if res["sugar"] is None or res["chol"] is None:
        st.info("You skipped some numbers, so this result is less accurate. A blood test will give a clearer picture.")

    banner = {"High": (st.error, "🔴 High diabetes risk"),
              "Moderate": (st.warning, "🟠 Moderate diabetes risk"),
              "Low": (st.success, "🟢 Low diabetes risk")}[res["level"]]
    banner[0](f"### {banner[1]}\nThis is a screening result, not a diagnosis. Only a blood test and a doctor "
              "can confirm diabetes.")

    m1, m2, m3 = st.columns(3)
    m1.metric("BMI", f"{res['bmi']:.1f}")
    m1.caption(bmi_status(res["bmi"]))
    m2.metric("Fasting blood sugar", f"{res['sugar']:.0f} mg/dL" if res["sugar"] is not None else "Not provided")
    m2.caption(sugar_status(res["sugar"]) if res["sugar"] is not None else "Get tested to find out")
    m3.metric("Cholesterol", f"{res['chol']} mg/dL" if res["chol"] is not None else "Not provided")
    m3.caption(chol_status(res["chol"]) if res["chol"] is not None else "Get tested to find out")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Why you got this result")
        for r in res["reasons"] or ["No major risk factors found from the values you entered."]:
            st.write(f"- {r}")
    with right:
        st.markdown("#### What to do next")
        for s in NEXT_STEPS[res["level"]]:
            st.write(f"- {s}")

    st.markdown(f"### 🥗 Your suggested diet: **{res['diet']}**")
    summary, eat, limit = DIET_INFO.get(res["diet"], ("", "", ""))
    if summary:
        st.write(summary)
        d1, d2 = st.columns(2)
        d1.success(f"**Eat more:** {eat}")
        d2.warning(f"**Eat less:** {limit}")
    with st.expander("See how other diets matched"):
        st.bar_chart(res["proba"])

    st.download_button("⬇️ Download my report", make_report(res), file_name="my_diabetes_diet_report.txt")

st.divider()
with st.expander("How does this work? / Limitations"):
    st.write("A model learned from 1,000 example records predicts the most suitable diet from your details. "
             "Your diabetes risk combines that prediction with standard blood-sugar ranges "
             "(normal below 100, prediabetes 100-125, diabetes range 126 and above, in mg/dL, fasting) "
             "and common risk factors such as age, weight, inactivity and cholesterol.")
    st.write("It is trained on a small dataset, so treat it as a guide only. It cannot replace a doctor, "
             "and it cannot diagnose diabetes.")
st.caption("⚠️ General information only. Always consult a qualified healthcare professional.")
