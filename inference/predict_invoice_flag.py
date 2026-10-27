from pathlib import Path

import joblib
import pandas as pd


MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "invoice_flagging"
    / "models"
)
MODEL_PATH = MODEL_DIR / "predict_flag_invoice.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"


def load_model(model_path: Path = MODEL_PATH):
    """
    Load the trained invoice flag classifier.
    """

    return joblib.load(model_path)


def load_scaler(scaler_path: Path = SCALER_PATH):
    """
    Load the scaler used during model training.
    """

    return joblib.load(scaler_path)


def predict_invoice_flag(input_data):
    """
    Predict invoice risk flag for new vendor invoices.

    Parameters
    ----------
    input_data : dict
        Invoice data containing the required features.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing the predicted invoice flag.
    """

    # Load trained model and scaler
    model = load_model()
    scaler = load_scaler()

    # Convert input dictionary into DataFrame
    input_df = pd.DataFrame(input_data)

    # Features must be in the same order as during training
    features = [
        "invoice_quantity",
        "invoice_dollars",
        "Freight",
        "total_brands",
        "total_item_quantity",
        "days_po_to_invoice",
        "total_item_dollars"
    ]

    # Select features
    X = input_df[features]

    # Scale the input data
    X_scaled = scaler.transform(X)

    model_prediction = model.predict(X_scaled)
    policy_flag = (
        (input_df["invoice_dollars"] - input_df["total_item_dollars"]).abs() > 5
    ) | (input_df["days_po_to_invoice"] > 10)
    input_df["Predicted_Flag"] = (
        (model_prediction == 1) | policy_flag.to_numpy()
    ).astype(int)

    return input_df


if __name__ == "__main__":

    # Example invoice for testing

    sample_data = {
        "invoice_quantity": [100],
        "invoice_dollars": [5000],
        "Freight": [200],
        "total_item_quantity": [100],
        "total_item_dollars": [5000]
    }

    prediction = predict_invoice_flag(sample_data)

    print(prediction)