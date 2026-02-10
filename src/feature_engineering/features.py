import os
import sys
import pandas as pd
import yaml
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.getcwd())

from src.utils.logger import get_logger

logger = get_logger(__name__)

class FeatureEngineering:

    def __init__(self, config_path: str, feature_config_path: str):
        self.config = self._read_yaml(config_path)
        self.feature_config = self._read_yaml(feature_config_path)

        self.input_path = self.config["data_ingestion"]["processed_data_path"]
        self.output_path = "data/processed/feature_data.csv"

        self.num_cols = self.feature_config["numerical_columns"]
        self.cat_cols = self.feature_config["categorical_columns"]
        self.target_col = self.feature_config["target_column"]

    def _read_yaml(self, path: str) -> dict:
        with open(path, "r") as file:
            return yaml.safe_load(file)

    def handle_missing_values(self, df: pd.DataFrame):
        logger.info("Handling missing values")

        for col in self.num_cols:
            df[col] = df[col].fillna(df[col].median())

        for col in self.cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0])

        return df


    def encode_categorical_features(self, df: pd.DataFrame):
        logger.info("Encoding categorical features")

        encoder = LabelEncoder()
        for col in self.cat_cols:
            df[col] = encoder.fit_transform(df[col])

        return df

    def run_feature_engineering(self):
        try:
            logger.info("Starting feature engineering pipeline")

            if not os.path.exists(self.input_path):
                raise FileNotFoundError("Processed data not found")

            df = pd.read_csv(self.input_path)

            df = self.handle_missing_values(df)
            df = self.encode_categorical_features(df)

            os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
            df.to_csv(self.output_path, index=False)

            logger.info("Feature engineering completed successfully")
            return self.output_path

        except Exception as e:
            logger.error("Feature engineering failed", exc_info=True)
            raise e


if __name__ == "__main__":
    fe = FeatureEngineering(
        config_path="src/config/config.yaml",
        feature_config_path="src/config/feature_config.yaml"
    )
    fe.run_feature_engineering()
