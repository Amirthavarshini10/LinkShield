
from ml.predict import predict_message
from ml.predict_category import CategoryPredictor


# Load the category model once.
category_predictor = CategoryPredictor()


def analyze_message(message):
    """
    Run binary scam detection first.
    Run category classification only when the message is classified as Scam.
    """

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid message.")

    # Stage 1: Binary scam detection.
    binary_result = predict_message(message)

    result = {
        "message": message,
        "prediction": binary_result["prediction"],
        "scam_probability": binary_result["scam_probability"],
        "legitimate_probability": binary_result["legitimate_probability"],
        "categories": [],
        "category_probabilities": {},
        "top_candidates": []
    }

    # Stage 2: Only classify scam messages.
    if binary_result["prediction"] == "Scam":

        category_result = category_predictor.predict_categories(message)

        result["categories"] = category_result["predicted_categories"]
        result["category_probabilities"] = category_result["probabilities"]
        result["top_candidates"] = category_result["top_candidates"]

    return result


if __name__ == "__main__":

    print("=" * 60)
    print("       LINKSHIELD COMBINED THREAT DETECTOR")
    print("=" * 60)

    print("Binary model: Loaded")
    print("Category model:", len(category_predictor.classifiers), "categories")

    while True:

        print("\nEnter a message to analyse.")
        message = input("Message (or type 'exit'): ").strip()

        if message.lower() == "exit":
            print("\nAnalysis completed.")
            break

        try:

            result = analyze_message(message)

            print("\n" + "-" * 60)
            print("LINKSHIELD ANALYSIS RESULT")
            print("-" * 60)

            print("Prediction:", result["prediction"])
            print("Scam Probability:", result["scam_probability"], "%")
            print("Legitimate Probability:", result["legitimate_probability"], "%")

            if result["prediction"] == "Scam":

                if result["categories"]:

                    print("\nDetected Scam Categories:")

                    for category in result["categories"]:
                        probability = result["category_probabilities"][category]

                        print(
                            f"  {category}: {probability * 100:.2f}%"
                        )

                else:
                    print("\nNo category crossed the prediction threshold.")
                    print("Top category candidates:")

                    for category, probability in result["top_candidates"]:
                        print(
                            f"  {category}: {probability * 100:.2f}%"
                        )

            else:
                print("\nNo scam category analysis was performed.")

            print("-" * 60)

        except Exception as error:
            print("Analysis error:", error)
