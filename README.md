# Diabetes Risk Screening & Diet Recommendation App

 https://diabetes-risk-diet-recommender-2yh2s8dds8g4g6frvxhjmb.streamlit.app/

## Overview
This project analyses 1,000 health records (age, BMI, blood sugar, cholesterol, activity level and goal) to find which factors separate different diet groups, using statistical hypothesis testing. It also includes a Streamlit web app that screens diabetes risk and recommends a personalised diet.

## Key Findings
> Replace the bracketed items with the results from your own notebook run.

- **[Feature X, e.g. Sugar_Level]** was the strongest factor separating diet groups (ANOVA F = **[value]**, p < 0.05).
- **[Feature Y]** also differed significantly across diet groups, while **[Feature Z]** showed no significant difference (p = **[value]**).
- **[Categorical feature, e.g. Goal]** was significantly associated with diet type (Chi-square p = **[value]**, Cramér's V = **[value]**), whereas **[feature]** was independent of diet.
- Average height of males and females **[did / did not]** differ significantly (Welch t-test p = **[value]**, mean difference = **[value]** cm).
- Height, Weight and BMI are strongly correlated (BMI is calculated from the other two), so they should not be treated as independent predictors.
- The best classification model was **[model name]** with a cross-validated macro-F1 of **[value]**.

## Screenshots

| App: input form | App: result page |
|---|---|
| ![Input form](images/app_form.png) | ![Result](images/app_result.png) |

| Correlation matrix | Mean values by diet |
|---|---|
| ![Correlation matrix](images/correlation_matrix.png) | ![Mean by diet](images/mean_by_diet.png) |

## Analysis Performed
- **Univariate:** distributions, skewness and kurtosis, KS and Anderson-Darling normality tests, CLT, bootstrap confidence intervals
- **Bivariate:** Chi-square tests of independence (with Cramér's V), one-way ANOVA (SSB, SSW, df, MSB, MSW, F, p-value), Tukey post-hoc tests
- **Group comparison:** male vs female height (Welch t-test, Mann-Whitney U, Cohen's d)
- **Multivariate:** pairplots, VIF, PCA, final correlation matrix

## Tech Stack
Python · Pandas · NumPy · SciPy · Scikit-learn · Seaborn · Matplotlib · Streamlit

## Project Structure
```
diabetes-risk-diet-recommender/
├── README.md
├── app.py                              # Streamlit web app
├── Diet_EDA_completed.ipynb            # EDA and hypothesis testing notebook
├── diet_recommendation_dataset_1000.csv
├── requirements.txt
└── images/                             # screenshots used in this README
```

## How to Run Locally
1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR-USERNAME/diabetes-risk-diet-recommender.git
   cd diabetes-risk-diet-recommender
   ```
2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```
3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Start the app**
   ```bash
   streamlit run app.py
   ```
   The app opens at `http://localhost:8501`.
5. **(Optional) Run the notebook**
   ```bash
   pip install scipy jupyter ipykernel
   jupyter notebook Diet_EDA_completed.ipynb
   ```

## How the App Works
1. The user enters age, gender, height, weight, activity level, goal, fasting blood sugar and cholesterol.
2. A classification model (best of Logistic Regression, Random Forest and Gradient Boosting by 5-fold cross-validation) suggests a diet.
3. A diabetes risk level (Low / Moderate / High) is calculated from standard fasting glucose ranges (normal below 100, prediabetes 100-125, diabetes range 126 and above, in mg/dL), the model's output and common risk factors.
4. The user gets plain-language reasons, next steps and a downloadable report.

## Limitations
- The dataset's target is a **diet category**, not a clinical diabetes diagnosis. The model predicts diet; diabetes risk is a screening estimate based on glucose ranges and risk factors.
- The dataset is small (1,000 rows), so results may not generalise to real populations.
- Blood sugar is assumed to be fasting glucose in mg/dL.
- The meaning of the `Goal` codes (0/1/2) is assumed to be Lose / Maintain / Gain weight.
- Inputs far outside the training range give less reliable results.

## Disclaimer
This project is for educational purposes only. It is **not a medical device** and does not provide a diagnosis or medical advice. Diabetes can only be confirmed by laboratory tests interpreted by a qualified healthcare professional.
