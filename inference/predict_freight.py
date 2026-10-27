from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "freight_cost_prediction"
    / "models"
    / "predict_freight_model.pkl"
)


def load_model(model_path: Path = MODEL_PATH):
    """Load the trained freight cost prediction model."""
    return joblib.load(model_path)


def predict_freight_cost(input_data):
    """Predict freight cost for new vendor invoices."""
    model = load_model()
    input_df = pd.DataFrame(input_data)
    features = list(model.feature_names_in_)
    input_df["Predicted_Freight"] = model.predict(input_df[features]).round()
    return input_df


if __name__ == "__main__":
    sample_data = {
        "Dollars": [18500, 9000, 3000, 200]
    }
    print(predict_freight_cost(sample_data))
