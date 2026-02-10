import os
import sys
import pandas as pd
import yaml

sys.path.append(os.getcwd())

from src.utils.logger import get_logger

logger = get_logger(__name__)

class DataValidation:

    def __init__(self, config_path: str, schema_path: str):
        self.config = self._read_yaml(config_path)
        self.schema = self._read_yaml(schema_path)

        self.data_path = self.config["data_ingestion"]["processed_data_path"]
        self.columns = self.schema["columns"]
        self.target_column = self.schema["target_column"]
        self.critical_columns = self.schema["critical_columns"]

    def _read_yaml(self, path: str) -> dict:
        with open(path, "r") as file:
            return yaml.safe_load(file)

    def validate_schema(self, df: pd.DataFrame):
        logger.info("Validating schema")

        missing_cols = set(self.columns.keys()) - set(df.columns)
        extra_cols = set(df.columns) - set(self.columns.keys())

        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        if extra_cols:
            logger.warning(f"Extra columns found: {extra_cols}")

        logger.info("Schema validation passed")

    def validate_missing_values(self, df: pd.DataFrame):
        logger.info("Checking missing values")

        for col in self.critical_columns:
            if df[col].isnull().sum() > 0:
                raise ValueError(f"Missing values found in critical column: {col}")

        logger.info("Missing value validation passed")

    def validate_target(self, df: pd.DataFrame):
        logger.info("Validating target column")

        if self.target_column not in df.columns:
            raise ValueError("Target column missing")

        if df[self.target_column].isnull().sum() > 0:
            raise ValueError("Target column contains missing values")

        logger.info("Target validation passed")

    def run_validation(self):
        try:
            logger.info("Starting data validation pipeline")

            if not os.path.exists(self.data_path):
                raise FileNotFoundError("Processed data not found")

            df = pd.read_csv(self.data_path)
            logger.info(f"Loaded data with shape {df.shape}")

            if df.shape[0] == 0:
                raise ValueError("Dataset has zero rows")

            self.validate_schema(df)
            self.validate_missing_values(df)
            self.validate_target(df)

            logger.info("Data validation completed successfully")
            return True

        except Exception as e:
            logger.error("Data validation failed", exc_info=True)
            raise e


if __name__ == "__main__":
    validator = DataValidation(
        config_path="src/config/config.yaml",
        schema_path="src/config/schema.yaml"
    )
    validator.run_validation()
