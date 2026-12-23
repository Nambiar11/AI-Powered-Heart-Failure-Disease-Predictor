import streamlit as st
import pandas as pd
import numpy as np
import pickle
from google import genai
client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"]
    )
st.set_page_config(page_title="HeartDiseasePredictor",layout="wide")
st.title("Heart Disease Predictor")
with open("xgboost.pkl","rb") as file:
    model=pickle.load(file)
def explain(data,pred):
    prompt=f""" You are an Cardiovascular information providing AI Assistant,
    Explain the output of the machine learning model in simple and professional language. 
    Give user the tips to improve based on the patient input. 
    Patient Input:{data}
    Predicted Output : {pred}
    """
    response=client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    return response.text



with st.form("Form"):
    st.subheader("Enter Patient details:")
    age=st.number_input("Age")
    sex=st.selectbox("Sex",["Male","Female"])
    ChestPainType=st.selectbox("Chest Pain Type",['ASY', 'ATA', 'NAP', 'TA'])
    RestingBP=st.number_input("BP")
    Cholesterol=st.number_input("Cholesterol")
    FastingBS=st.selectbox("FastingBS > 120 mg/dl",["N","Y"])
    RestingECG=st.selectbox("RestingECG",['LVH', 'Normal', 'ST'])
    MaxHR=st.number_input("MaxHR")
    ExerciseAngina=st.selectbox("ExerciseAngina",['N', 'Y'])
    Oldpeak=st.number_input("Oldpeak")
    ST_Slope=st.selectbox("ST Slope",['Down', 'Flat', 'Up'])

    submit=st.form_submit_button("Predict")

if submit:
    sex_map={'Female':0, 'Male':1}
    ChestPainType_map={'ASY':0, 'ATA':1, 'NAP':2, 'TA':3}
    RestingECG_map={'LVH':0, 'Normal':1, 'ST':2}
    ExerciseAngina_map={'N':0, 'Y':1}
    FastingBS_map={'N':0, 'Y':1}
    ST_Slope_map={'Down':0, 'Flat':1, 'Up':2}
    df=pd.DataFrame({
        "Age":[age],
        "Sex":[sex_map[sex]],
        "ChestPainType":[ChestPainType_map[ChestPainType]],
        "RestingBP":[RestingBP],
        "Cholesterol":[Cholesterol],
        "FastingBS":[FastingBS_map[FastingBS]],
        "RestingECG":[RestingECG_map[RestingECG]],
        "MaxHR":[MaxHR],
        "ExerciseAngina":[ExerciseAngina_map[ExerciseAngina]],
        "Oldpeak":[Oldpeak],
        "ST_Slope":[ST_Slope_map[ST_Slope]]
    })
    
    prediction=model.predict(df)[0]
    if prediction==1:
        st.success("Risk of Heart Failure Disease")
    else:
        st.success("No risk")
    with st.spinner("Analysing results"):
            explaination=explain(df,prediction)
            st.markdown(explaination)
            
            


