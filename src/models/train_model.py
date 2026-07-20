"""
Module 5: Model Training
---------------------------
This module trains a machine learning model to recognize hand gestures
based on the landmark data we collected in Module 4
(dataset/hand_landmarks.csv).

Steps performed:
1. Load the CSV dataset.
2. Split it into features (the 63 landmark numbers) and labels (gesture names).
3. Convert text labels (e.g. "Hello") into numbers, since ML models need numbers.
4. Split data into training and testing sets.
5. Train a RandomForestClassifier on the training data.
6. Evaluate it on the testing data (accuracy + confusion matrix).
7. Save the trained model and label encoder to disk for later use.

This module does NOT use the webcam. It only works with the CSV file
that was already collected.
"""

import pandas as pd                                   # For loading and handling the CSV data
import joblib                                          # For saving/loading the trained model to disk
import os                                               # For creating folders

from sklearn.model_selection import train_test_split    # Splits data into train/test sets
from sklearn.ensemble import RandomForestClassifier      # The ML model we are training
from sklearn.preprocessing import LabelEncoder            # Converts text labels into numbers
from sklearn.metrics import accuracy_score, confusion_matrix  # For evaluating the model


def load_dataset(csv_path="dataset/hand_landmarks.csv"):
    """
    Loads the landmark CSV file into a pandas DataFrame (a table-like structure).
    Raises a clear error if the file doesn't exist, so we fail early
    instead of getting a confusing error later.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Please run the landmark_dataset_collector.py module first to collect data."
        )

    data = pd.read_csv(csv_path)  # Read the CSV into a table
    return data


def split_features_and_labels(data):
    """
    Splits the dataset into:
    - X (features): all the landmark coordinate columns (x0, y0, z0, ..., z20)
    - y (labels): the "label" column, e.g. "Hello", "Yes"

    We drop the "label" column from X because that's what we're trying
    to PREDICT, not something the model should be given as an input.
    """
    X = data.drop("label", axis=1)  # axis=1 means drop a COLUMN (not a row)
    y = data["label"]               # just the label column
    return X, y


def encode_labels(y):
    """
    Machine learning models work with numbers, not text.
    LabelEncoder converts each unique gesture name into a number.
    Example: "Hello" -> 0, "Thanks" -> 1, "Yes" -> 2

    Returns the encoded numeric labels AND the encoder itself
    (we need the encoder later to convert numbers back to gesture names).
    """
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)  # learns the mapping and converts y
    return y_encoded, label_encoder


def train_model(X_train, y_train):
    """
    Creates and trains a RandomForestClassifier.

    A Random Forest is a collection of many small "decision trees".
    Each tree looks at the landmark numbers and makes its own guess
    about which gesture it is; the forest then takes a majority vote
    across all trees to make the final prediction. This makes it more
    accurate and less likely to make random mistakes than a single tree.

    n_estimators=100 -> build 100 decision trees in the forest
    random_state=42  -> makes results reproducible (same results every run)
    """
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)  # This is where the actual "learning" happens
    return model


def evaluate_model(model, X_test, y_test, label_encoder):
    """
    Tests the trained model on data it has NEVER seen before (X_test),
    and prints how well it performed.
    """
    predictions = model.predict(X_test)  # Ask the model to guess the labels for test data

    # Accuracy = (number of correct predictions) / (total predictions)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

    # Confusion matrix shows exactly which gestures get mixed up with which.
    # Rows = actual gesture, Columns = predicted gesture.
    # Perfect predictions would show numbers only on the diagonal.
    matrix = confusion_matrix(y_test, predictions)
    print("\nConfusion Matrix:")
    print("(Rows = actual gesture, Columns = predicted gesture)")
    print("Gesture order:", list(label_encoder.classes_))
    print(matrix)


def save_model_and_encoder(model, label_encoder, model_folder="trained_models"):
    """
    Saves the trained model and the label encoder to disk as .pkl files,
    so we can load them later in the real-time prediction module without
    needing to retrain every time.
    """
    if not os.path.exists(model_folder):
        os.makedirs(model_folder)

    model_path = os.path.join(model_folder, "sign_language_model.pkl")
    encoder_path = os.path.join(model_folder, "label_encoder.pkl")

    joblib.dump(model, model_path)            # Save the trained RandomForest
    joblib.dump(label_encoder, encoder_path)   # Save the label encoder (number <-> gesture name mapping)

    print(f"\nModel saved to: {model_path}")
    print(f"Label encoder saved to: {encoder_path}")


def run_training():
    """
    Main function that runs the full training pipeline step by step.
    """
    print("Loading dataset...")
    data = load_dataset()
    print(f"Loaded {len(data)} samples with {data['label'].nunique()} unique gestures.")

    # Step 1: Separate the landmark numbers (X) from the gesture names (y)
    X, y = split_features_and_labels(data)

    # Step 2: Convert gesture names into numbers the model can understand
    y_encoded, label_encoder = encode_labels(y)

    # Step 3: Split data into training (80%) and testing (20%) sets
    # test_size=0.2 -> 20% of data reserved for testing
    # random_state=42 -> ensures the same split happens every time we run this
    # stratify=y_encoded -> keeps the same proportion of each gesture in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

    # Step 4: Train the RandomForestClassifier
    print("\nTraining the model...")
    model = train_model(X_train, y_train)

    # Step 5: Evaluate how well it performs on unseen test data
    evaluate_model(model, X_test, y_test, label_encoder)

    # Step 6: Save the trained model and label encoder for later use
    save_model_and_encoder(model, label_encoder)


if __name__ == "__main__":
    run_training()