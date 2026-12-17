
# test.py

import unittest

from model import load_data, train_model, predict_score


class TestStudentPerformance(unittest.TestCase):

    def test_load_data(self):

        data = load_data()

        self.assertFalse(data.empty)
        self.assertIn("final_score", data.columns)


    def test_train_model(self):

        model, accuracy = train_model()

        self.assertIsNotNone(model)
        self.assertIsInstance(accuracy, float)


    def test_prediction(self):

        model, accuracy = train_model()

        prediction = predict_score(
            model,
            5,
            75,
            60
        )

        self.assertGreater(prediction, 0)
        self.assertLess(prediction, 100)


if __name__ == "__main__":
    unittest.main()
