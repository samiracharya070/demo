
# model.py

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load dataset
def load_data():
    data = pd.read_csv("data.csv")
    return data


# Train machine learning model
def train_model():

    data = load_data()

    X = data[["hours_studied", "attendance", "previous_score"]]
    y = data["final_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    return model, accuracy


# Predict student performance
def predict_score(model, hours, attendance, previous_score):

    input_data = pd.DataFrame([{
        "hours_studied": hours,
        "attendance": attendance,
        "previous_score": previous_score
    }])

    prediction = model.predict(input_data)

    return prediction[0]
