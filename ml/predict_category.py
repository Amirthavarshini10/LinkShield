
import os
import json
import numpy as np
from scipy.sparse import csr_matrix

from ml.tfidf import TFIDFVectorizer


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "ml", "category_model.json")


class CategoryPredictor:

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = self._load_model()

        # Reconstruct the trained TF-IDF vectorizer.
        self.vectorizer = TFIDFVectorizer(
            ngram_range=tuple(self.model["ngram_range"])
        )

        self.vectorizer.vocabulary = self.model["vocabulary"]
        self.vectorizer.idf = self.model["idf"]

        self.threshold = float(self.model["threshold"])
        self.classifiers = self.model["classifiers"]

        # Check that every classifier matches the vocabulary size.
        expected_features = len(self.vectorizer.vocabulary)

        for category, classifier in self.classifiers.items():
            if len(classifier["weights"]) != expected_features:
                raise ValueError(
                    f"Feature mismatch for {category}: "
                    f"expected {expected_features}, "
                    f"got {len(classifier['weights'])}"
                )

    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Category model not found: {self.model_path}"
            )

        with open(self.model_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def predict_categories(self, message):

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Please enter a valid message.")

        # Transform message using the saved TF-IDF vocabulary and IDF.
        features = self.vectorizer.transform([message])

        probabilities = {}

        # Predict probability for each of the 27 categories.
        for category, classifier in self.classifiers.items():

            weights = np.asarray(
                classifier["weights"], dtype=float
            )

            bias = float(classifier["bias"])

            score = float(features.dot(weights)[0]) + bias

            # Numerically stable sigmoid.
            if score >= 0:
                probability = 1.0 / (1.0 + np.exp(-score))
            else:
                exp_score = np.exp(score)
                probability = exp_score / (1.0 + exp_score)

            probabilities[category] = float(probability)

        # Select all categories above the trained threshold.
        predicted_categories = [
            category
            for category, probability in probabilities.items()
            if probability >= self.threshold
        ]

        predicted_categories.sort(
            key=lambda category: probabilities[category],
            reverse=True
        )

        # Show the top three candidates if no category crosses threshold.
        top_candidates = sorted(
            probabilities.items(),
            key=lambda item: item[1],
            reverse=True
        )[:3]

        return {
            "message": message,
            "threshold": self.threshold,
            "predicted_categories": predicted_categories,
            "probabilities": dict(
                sorted(
                    probabilities.items(),
                    key=lambda item: item[1],
                    reverse=True
                )
            ),
            "top_candidates": top_candidates if not predicted_categories else []
        }


def predict_categories(message):
    predictor = CategoryPredictor()
    return predictor.predict_categories(message)


if __name__ == "__main__":

    print("=" * 55)
    print("          LINKSHIELD CATEGORY PREDICTOR")
    print("=" * 55)

    predictor = CategoryPredictor()

    print(f"Loaded categories: {len(predictor.classifiers)}")
    print(f"TF-IDF vocabulary: {len(predictor.vectorizer.vocabulary)}")
    print(f"Prediction threshold: {predictor.threshold}")

    while True:

        print("\nEnter a message to analyse.")
        message = input("Message (or type 'exit'): ").strip()

        if message.lower() == "exit":
            print("Category prediction testing completed.")
            break

        try:
            result = predictor.predict_categories(message)

            print("\n" + "-" * 55)
            print("PREDICTION RESULTS")
            print("-" * 55)

            if result["predicted_categories"]:

                print("\nDetected categories:")

                for category in result["predicted_categories"]:
                    probability = result["probabilities"][category]

                    print(
                        f"  {category}: {probability * 100:.2f}%"
                    )

            else:
                print("\nNo category crossed the prediction threshold.")
                print("Top 3 candidates (not confirmed classifications):")

                for category, probability in result["top_candidates"]:
                    print(
                        f"  {category}: {probability * 100:.2f}%"
                    )

            print("-" * 55)

        except Exception as error:
            print(f"Prediction error: {error}")
