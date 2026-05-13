import os
from dataclasses import dataclass

from src.constants import *
from src.utils.main_utils import read_yaml_file


@dataclass
class DataIngestionConfig:
    def __init__(self):
        self.config = read_yaml_file(CONFIG_PATH)

        data_ingestion_config = self.config.get("data_ingestion_config", {})

        self.BUCKET_NAME: str = data_ingestion_config.get("bucket_name")
        self.ZIP_FILE_NAME: str = data_ingestion_config.get("zip_file_name")

        self.DATA_INGESTION_ARTIFACTS_DIR: str = os.path.join(
            os.getcwd(),
            ARTIFACTS_DIR,
            DATA_INGESTION_ARTIFACTS_DIR,
        )

        self.ZIP_FILE_PATH: str = os.path.join(
            self.DATA_INGESTION_ARTIFACTS_DIR,
            self.ZIP_FILE_NAME,
        )


@dataclass
class DataTransformationConfig:
    def __init__(self):
        self.config = read_yaml_file(CONFIG_PATH)

        data_transformation_config = self.config.get(
            "data_transformation_config", {}
        )

        self.STD: list = data_transformation_config.get("std")
        self.MEAN: list = data_transformation_config.get("mean")
        self.IMG_SIZE: int = data_transformation_config.get("img_size")
        self.DEGREE_N: int = data_transformation_config.get("degree_n")
        self.DEGREE_P: int = data_transformation_config.get("degree_p")
        self.TRAIN_RATIO: float = data_transformation_config.get("train_ratio")
        self.VALID_RATIO: float = data_transformation_config.get("valid_ratio")

        self.DATA_TRANSFORMATION_ARTIFACTS_DIR: str = os.path.join(
            os.getcwd(),
            ARTIFACTS_DIR,
            DATA_TRANSFORMATION_ARTIFACTS_DIR,
        )

        self.TRAIN_TRANSFORM_OBJECT_FILE_PATH: str = os.path.join(
            self.DATA_TRANSFORMATION_ARTIFACTS_DIR,
            DATA_TRANSFORMATION_TRAIN_FILE_NAME,
        )

        self.VALID_TRANSFORM_OBJECT_FILE_PATH: str = os.path.join(
            self.DATA_TRANSFORMATION_ARTIFACTS_DIR,
            DATA_TRANSFORMATION_VALID_FILE_NAME,
        )

        self.TEST_TRANSFORM_OBJECT_FILE_PATH: str = os.path.join(
            self.DATA_TRANSFORMATION_ARTIFACTS_DIR,
            DATA_TRANSFORMATION_TEST_FILE_NAME,
        )


@dataclass
class ModelTrainerConfig:
    def __init__(self):
        self.config = read_yaml_file(CONFIG_PATH)

        model_trainer_config = self.config.get("model_trainer_config", {})

        self.LR: float = model_trainer_config.get("lr")
        self.EPOCHS: int = model_trainer_config.get("epochs")
        self.NUM_WORKERS: int = model_trainer_config.get("num_workers")
        self.BATCH_SIZE: int = model_trainer_config.get("batch_size")

        self.MODEL_TRAINER_ARTIFACTS_DIR: str = os.path.join(
            os.getcwd(),
            ARTIFACTS_DIR,
            MODEL_TRAINER_ARTIFACTS_DIR,
        )

        self.TRAINED_MODEL_PATH: str = os.path.join(
            self.MODEL_TRAINER_ARTIFACTS_DIR,
            TRAINED_MODEL_PATH,
        )


@dataclass
class ModelEvaluationConfig:
    def __init__(self):
        self.config = read_yaml_file(CONFIG_PATH)

        model_evaluation_config = self.config.get(
            "model_evaluation_config", {}
        )

        self.MODEL_NAME: str = MODEL_NAME
        self.BUCKET_NAME: str = model_evaluation_config.get("bucket_name")
        self.BATCH_SIZE: int = model_evaluation_config.get("batch_size")
        self.NUM_WORKERS: int = model_evaluation_config.get("num_workers")

        self.MODEL_EVALUATION_ARTIFACTS_DIR: str = os.path.join(
            os.getcwd(),
            ARTIFACTS_DIR,
            MODEL_EVALUATION_ARTIFACTS_DIR,
        )

        self.BEST_MODEL_DIR: str = os.path.join(
            self.MODEL_EVALUATION_ARTIFACTS_DIR,
            BEST_MODEL_DIR,
        )


@dataclass
class ModelPusherConfig:
    def __init__(self):
        self.config = read_yaml_file(CONFIG_PATH)

        model_pusher_config = self.config.get("model_pusher_config")

        if model_pusher_config is None:
            model_pusher_config = {}

        self.MODEL_NAME: str = MODEL_NAME
        self.BUCKET_NAME: str = model_pusher_config.get("bucket_name")