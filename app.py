import streamlit as st
import pandas as pd
import joblib

# Load trained model + label encoder
model = joblib.load("best_model_xg_boost.pkl")
le = joblib.load("label_encoder.pkl")

st.title("Employee Performance Prediction")

# Form inputs
with st.form("emp_form"):
    Age = st.number_input("Age", 18, 65, 30)
    DistanceFromHome = st.number_input("DistanceFromHome", 0, 50, 5)
    EmpEducationLevel = st.selectbox("EmpEducationLevel", [1, 2, 3, 4, 5])
    EmpEnvironmentSatisfaction = st.selectbox("EmpEnvironmentSatisfaction", [1, 2, 3, 4])
    EmpHourlyRate = st.number_input("EmpHourlyRate", 10, 200, 50)
    EmpJobInvolvement = st.selectbox("EmpJobInvolvement", [1, 2, 3, 4])
    EmpJobLevel = st.selectbox("EmpJobLevel", [1, 2, 3, 4, 5])
    EmpJobSatisfaction = st.selectbox("EmpJobSatisfaction", [1, 2, 3, 4, 5])
    NumCompaniesWorked = st.number_input("NumCompaniesWorked", 0, 20, 3)
    EmpLastSalaryHikePercent = st.number_input("EmpLastSalaryHikePercent", 0, 50, 15)
    EmpRelationshipSatisfaction = st.selectbox("EmpRelationshipSatisfaction", [1, 2, 3, 4])
    TotalWorkExperienceInYears = st.number_input("TotalWorkExperienceInYears", 0, 40, 10)
    TrainingTimesLastYear = st.number_input("TrainingTimesLastYear", 0, 10, 2)
    EmpWorkLifeBalance = st.selectbox("EmpWorkLifeBalance", [1, 2, 3, 4])
    ExperienceYearsAtThisCompany = st.number_input("ExperienceYearsAtThisCompany", 0, 40, 5)
    ExperienceYearsInCurrentRole = st.number_input("ExperienceYearsInCurrentRole", 0, 20, 3)
    YearsSinceLastPromotion = st.number_input("YearsSinceLastPromotion", 0, 20, 2)
    YearsWithCurrManager = st.number_input("YearsWithCurrManager", 0, 20, 3)

    Gender = st.selectbox("Gender", ["Male", "Female"])
    EducationBackground = st.selectbox(
        "EducationBackground",
        ["Marketing", "Life Sciences", "Medical", "Technical Degree", "Human Resources", "Other"]
    )
    MaritalStatus = st.selectbox("MaritalStatus", ["Single", "Married", "Divorced"])
    EmpDepartment = st.selectbox("EmpDepartment", ["Sales", "Development", "Research & Development", "Human Resources"])
    EmpJobRole = st.selectbox(
        "EmpJobRole",
        ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director",
         "Healthcare Representative", "Manager", "Human Resources", "Research Director", "Sales Representative"]
    )
    BusinessTravelFrequency = st.selectbox("BusinessTravelFrequency", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    OverTime = st.selectbox("OverTime", ["Yes", "No"])

    submitted = st.form_submit_button("Predict")

if submitted:
    # Create input dataframe
    input_data = pd.DataFrame([{
        "Age": Age,
        "DistanceFromHome": DistanceFromHome,
        "EmpEducationLevel": EmpEducationLevel,
        "EmpEnvironmentSatisfaction": EmpEnvironmentSatisfaction,
        "EmpHourlyRate": EmpHourlyRate,
        "EmpJobInvolvement": EmpJobInvolvement,
        "EmpJobLevel": EmpJobLevel,
        "EmpJobSatisfaction": EmpJobSatisfaction,
        "NumCompaniesWorked": NumCompaniesWorked,
        "EmpLastSalaryHikePercent": EmpLastSalaryHikePercent,
        "EmpRelationshipSatisfaction": EmpRelationshipSatisfaction,
        "TotalWorkExperienceInYears": TotalWorkExperienceInYears,
        "TrainingTimesLastYear": TrainingTimesLastYear,
        "EmpWorkLifeBalance": EmpWorkLifeBalance,
        "ExperienceYearsAtThisCompany": ExperienceYearsAtThisCompany,
        "ExperienceYearsInCurrentRole": ExperienceYearsInCurrentRole,
        "YearsSinceLastPromotion": YearsSinceLastPromotion,
        "YearsWithCurrManager": YearsWithCurrManager,
        "Gender": Gender,
        "EducationBackground": EducationBackground,
        "MaritalStatus": MaritalStatus,
        "EmpDepartment": EmpDepartment,
        "EmpJobRole": EmpJobRole,
        "BusinessTravelFrequency": BusinessTravelFrequency,
        "OverTime": OverTime
    }])

    # Prediction
    pred_enc = model.predict(input_data)[0]
    pred = le.inverse_transform([pred_enc])[0]

    st.success(f"Predicted Performance Rating: **{pred}**")

    # Show prediction probabilities
    proba = model.predict_proba(input_data)[0]
    prob_df = pd.DataFrame({"Performance Rating": le.classes_, "Probability": proba})
    st.bar_chart(prob_df.set_index("Performance Rating"))

# Dashboard
st.subheader("Upload Employee Dataset")
file = st.file_uploader("Upload employee data (XLS/XLSX)", type=["xls", "xlsx"])
if file:
    data = pd.read_excel(file)
    st.write(data.head())
    st.bar_chart(data["EmpDepartment"].value_counts())
