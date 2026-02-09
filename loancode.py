# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
#load the datset
data = pd.read_csv("loan_data.csv")
data.head()
#understand the dataset
data.shape
#show thes number of r amd c
dat.info()
#show the datatype and missing values
data.isnull().sum()
#handle the missing values
data['LoanAmount'].fillna(data['LoanAmount'].mean(), inplace=True)
data['Loan_Amount_Term'].fillna(data['Loan_Amount_Term'].mode()[0], inplace=True)
data['Credit_History'].fillna(data['Credit_History'].mode()[0], inplace=True)
#categorical column
data['Gender'].fillna(data['Gender'].mode()[0], inplace=True)
data['Married'].fillna(data['Married'].mode()[0], inplace=True)
data['Dependents'].fillna(data['Dependents'].mode()[0], inplace=True)
data['Self_Employed'].fillna(data['Self_Employed'].mode()[0], inplace=True)
#Encode categorical data
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

columns = ['Gender','Married','Dependents','Education',
           'Self_Employed','Property_Area','Loan_Status']

for col in columns:
    data[col] = le.fit_transform(data[col])
#slipt i/p and o/p
    X = data.drop('Loan_Status', axis=1)
    y = data['Loan_Status']
#train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
#train ml model
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
#model trained on historical loan data
y_pred = model.predict(X_test)
y_pred
#evalute model performence
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
#predictive new customer
new_customer = np.array([[1, 1, 0, 1, 0, 5000, 0, 150, 360, 1, 2]])
prediction = model.predict(new_customer)

if prediction == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")
