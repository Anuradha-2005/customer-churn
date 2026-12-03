# coding: utf-8

import pickle
from flask import Flask, render_template, request
import pandas as pd
import numpy as np

app = Flask(__name__)

df_1 = pd.read_csv("first_telc.csv")
model = pickle.load(open("model.sav", "rb"))

@app.route("/")
def loadPage():
    return render_template('home.html', query="")


@app.route("/", methods=['POST'])
def predict():
    # Retrieve form values
    inputQuery1 = request.form['query1']    # SeniorCitizen
    inputQuery2 = request.form['query2']    # MonthlyCharges
    inputQuery3 = request.form['query3']    # TotalCharges
    inputQuery4 = request.form['query4']    # gender
    inputQuery5 = request.form['query5']    # Partner
    inputQuery6 = request.form['query6']    # Dependents
    inputQuery7 = request.form['query7']    # PhoneService
    inputQuery8 = request.form['query8']    # MultipleLines
    inputQuery9 = request.form['query9']    # InternetService
    inputQuery10 = request.form['query10']  # OnlineSecurity
    inputQuery11 = request.form['query11']  # OnlineBackup
    inputQuery12 = request.form['query12']  # DeviceProtection
    inputQuery13 = request.form['query13']  # TechSupport
    inputQuery14 = request.form['query14']  # StreamingTV
    inputQuery15 = request.form['query15']  # StreamingMovies
    inputQuery16 = request.form['query16']  # Contract
    inputQuery17 = request.form['query17']  # PaperlessBilling
    inputQuery18 = request.form['query18']  # PaymentMethod
    inputQuery19 = request.form['query19']  # tenure

    # Format user input row with explicit numeric conversions
    data = [[
        int(inputQuery1), 
        float(inputQuery2), 
        float(inputQuery3), 
        inputQuery4, 
        inputQuery5, 
        inputQuery6, 
        inputQuery7, 
        inputQuery8, 
        inputQuery9, 
        inputQuery10, 
        inputQuery11, 
        inputQuery12, 
        inputQuery13, 
        inputQuery14,
        inputQuery15, 
        inputQuery16, 
        inputQuery17, 
        inputQuery18, 
        int(inputQuery19)
    ]]
    
    new_df = pd.DataFrame(data, columns=[
        'SeniorCitizen', 'MonthlyCharges', 'TotalCharges', 'gender', 
        'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService',
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
        'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
        'PaymentMethod', 'tenure'
    ])
    
    # Combine historical template data with new user record
    df_2 = pd.concat([df_1, new_df], ignore_index=True) 
    
    # Group tenure in 12-month bins
    labels = ["{0} - {1}".format(i, i + 11) for i in range(1, 72, 12)]
    df_2['tenure_group'] = pd.cut(df_2['tenure'].astype(int), range(1, 80, 12), right=False, labels=labels)
    df_2.drop(columns=['tenure'], inplace=True)
    
    # Categorical columns to encode
    categorical_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService',
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaperlessBilling', 'PaymentMethod', 'tenure_group'
    ]
    
    # One-hot encode categorical features
    df_dummies = pd.get_dummies(df_2[categorical_cols])
    
    # Combine numeric features (SeniorCitizen, MonthlyCharges, TotalCharges) with dummy columns
    numeric_cols = ['SeniorCitizen', 'MonthlyCharges', 'TotalCharges']
    final_features_df = pd.concat([df_2[numeric_cols], df_dummies], axis=1)
    
    # Extract the user's row
    user_row = final_features_df.tail(1)
    
    # Align columns to match the trained model's feature structure
    if hasattr(model, "feature_names_in_"):
        user_row = user_row.reindex(columns=model.feature_names_in_, fill_value=0)
    
    # Predict
    single = model.predict(user_row)[0]
    probablity = model.predict_proba(user_row)[:, 1][0]
    
    conf_score = round(probablity * 100, 2)
    if single == 1:
        o1 = "This customer is likely to be churned!!"
        o2 = f"Confidence: {conf_score}%"
    else:
        o1 = "This customer is likely to continue!!"
        o2 = f"Confidence: {round((100 - conf_score), 2)}%"
        
    return render_template('home.html', output1=o1, output2=o2, 
                           query1=inputQuery1, query2=inputQuery2, query3=inputQuery3,
                           query4=inputQuery4, query5=inputQuery5, query6=inputQuery6,
                           query7=inputQuery7, query8=inputQuery8, query9=inputQuery9,
                           query10=inputQuery10, query11=inputQuery11, query12=inputQuery12,
                           query13=inputQuery13, query14=inputQuery14, query15=inputQuery15,
                           query16=inputQuery16, query17=inputQuery17, query18=inputQuery18,
                           query19=inputQuery19)

if __name__ == "__main__":
    app.run(debug=True)