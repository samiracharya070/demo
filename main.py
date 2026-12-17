
# main.py

from model import train_model, predict_score


def main():

    print("Student Performance Prediction System")

    # Train model
    model, accuracy = train_model()

    print(f"\nModel Accuracy: {accuracy:.2f}")

    # Take user input
    hours = float(input("Enter study hours: "))
    attendance = float(input("Enter attendance percentage: "))
    previous_score = float(input("Enter previous score: "))

    # Make prediction
    result = predict_score(
        model,
        hours,
        attendance,
        previous_score
    )

    print(f"\nPredicted Final Score: {result:.2f}")


if __name__ == "__main__":
    main()
