import os
import sys
import pandas as pd
import yaml

sys.path.append(os.getcwd())

from src.utils.logger import get_logger

logger = get_logger(__name__)

class DataIngestion:
    def __init__(self, config_path: str):
        self.config = self._read_config(config_path)
        self.raw_data_path = self.config["data_ingestion"]["raw_data_path"]
        self.processed_data_path = self.config["data_ingestion"]["processed_data_path"]

    def _read_config(self, path: str) -> dict:
        logger.info("Reading configuration file")
        with open(path, "r") as file:
            return yaml.safe_load(file)

    def ingest_data(self):
        try:
            logger.info("Starting data ingestion process")

            if not os.path.exists(self.raw_data_path):
                raise FileNotFoundError(f"Raw data not found at {self.raw_data_path}")

            df = pd.read_csv(self.raw_data_path)
            logger.info(f"Raw data loaded with shape: {df.shape}")

            os.makedirs(os.path.dirname(self.processed_data_path), exist_ok=True)
            df.to_csv(self.processed_data_path, index=False)

            logger.info(
                f"Processed data saved to {self.processed_data_path}"
            )

            return self.processed_data_path

        except Exception as e:
            logger.error("Data ingestion failed", exc_info=True)
            raise e


if __name__ == "__main__":
    ingestion = DataIngestion("src/config/config.yaml")
    ingestion.ingest_data()
