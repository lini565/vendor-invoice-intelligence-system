import joblib
import pandas as pd


MODEL_PATH = "../models/predict_flag_invoice.pkl"
SCALER_PATH = "../models/scaler.pkl"


def load_model(model_path: str = MODEL_PATH):
    """
    Load the trained invoice flag classifier.
    """

    with open(model_path, "rb") as f:
        model = joblib.load(f)

    return model


def load_scaler(scaler_path: str = SCALER_PATH):
    """
    Load the scaler used during model training.
    """

    with open(scaler_path, "rb") as f:
        scaler = joblib.load(f)

    return scaler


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
        "total_item_quantity",
        "total_item_dollars"
    ]

    # Select features
    X = input_df[features]

    # Scale the input data
    X_scaled = scaler.transform(X)

    # Make prediction
    input_df["Predicted_Flag"] = model.predict(X_scaled)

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