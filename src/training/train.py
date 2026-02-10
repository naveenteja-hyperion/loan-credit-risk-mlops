import os
import sys
import json
import pandas as pd
from datetime import datetime

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# Make src importable
sys.path.append(os.getcwd())

from src.utils.logger import get_logger
from src.evaluation.metrics import classification_metrics

logger = get_logger(__name__)

MODEL_REGISTRY = "models/registry"
MLFLOW_EXPERIMENT_NAME = "Loan-Credit-Risk"

class ModelTrainer:

    def __init__(self):
        self.data_path = "data/processed/feature_data.csv"
        self.target_col = "Loan_Status"
        self.random_state = 42

    def load_data(self):
        logger.info("Loading feature data")

        if not os.path.exists(self.data_path):
            raise FileNotFoundError("Feature data not found")

        df = pd.read_csv(self.data_path)

        X = df.drop(columns=[self.target_col, "Loan_ID"], errors="ignore")
        y = df[self.target_col]

        return X, y

    def train(self):
        logger.info("Starting model training pipeline")

        X, y = self.load_data()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=self.random_state,
            stratify=y
        )

        pipeline = Pipeline(steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ])

        # ---------------- MLflow starts here ----------------
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

        with mlflow.start_run():

            pipeline.fit(X_train, y_train)
            logger.info("Model training completed")

            y_pred = pipeline.predict(X_test)
            metrics = classification_metrics(y_test, y_pred)

            logger.info(f"Evaluation Metrics: {metrics}")

            # Log parameters
            mlflow.log_param("model_type", "LogisticRegression")
            mlflow.log_param("max_iter", 1000)
            mlflow.log_param("random_state", self.random_state)

            # Log metrics
            for key, value in metrics.items():
                mlflow.log_metric(key, value)

            # Log model to MLflow Registry
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="loan_risk_model",
                registered_model_name="LoanRiskModel"
            )

            # Also save local artifacts (bank-grade backup)
            self.save_artifacts(pipeline, metrics)

    def save_artifacts(self, model, metrics: dict):
        os.makedirs(MODEL_REGISTRY, exist_ok=True)

        version = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = f"{MODEL_REGISTRY}/loan_model_{version}.pkl"
        metrics_path = f"{MODEL_REGISTRY}/metrics_{version}.json"

        joblib.dump(model, model_path)

        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)

        logger.info(f"Model saved locally at {model_path}")
        logger.info(f"Metrics saved locally at {metrics_path}")


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train()
