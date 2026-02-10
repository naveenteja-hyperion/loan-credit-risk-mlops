import os
import joblib
import pandas as pd

MODEL_REGISTRY = "models/registry"

class LoanRiskPredictor:

    def __init__(self):
        self.model = self._load_latest_model()

    def _load_latest_model(self):
        models = [
            f for f in os.listdir(MODEL_REGISTRY)
            if f.startswith("loan_model_") and f.endswith(".pkl")
        ]

        if not models:
            raise FileNotFoundError("No trained model found in registry")

        latest_model = sorted(models)[-1]
        model_path = os.path.join(MODEL_REGISTRY, latest_model)

        return joblib.load(model_path)

    def predict(self, input_data: dict):
        df = pd.DataFrame([input_data])
        prediction = self.model.predict(df)[0]
        probability = self.model.predict_proba(df)[0][1]

        return {
            "prediction": prediction,
            "risk_probability": round(probability, 4)
        }
