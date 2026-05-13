import sys

from src.logger import logging
from src.exception import CustomException

from src.components.model_pusher import ModelPusher
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluation import ModelEvaluation

from src.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
)

from src.entity.artifact_entity import (
    DataIngestionArtifacts,
    DataTransformationArtifacts,
    ModelTrainerArtifacts,
    ModelEvaluationArtifacts,
    ModelPusherArtifacts,
)


class TrainingPipeline:
    def __init__(self):
        self.data_ingestion_config = DataIngestionConfig()
        self.data_transformation_config = DataTransformationConfig()
        self.model_trainer_config = ModelTrainerConfig()
        self.model_evaluation_config = ModelEvaluationConfig()
        self.model_pusher_config = ModelPusherConfig()

    def start_data_ingestion(self) -> DataIngestionArtifacts:
        logging.info("Entered start_data_ingestion method")

        try:
            data_ingestion = DataIngestion(
                data_ingestion_config=self.data_ingestion_config
            )

            data_ingestion_artifacts = data_ingestion.initiate_data_ingestion()

            logging.info("Exited start_data_ingestion method")
            return data_ingestion_artifacts

        except Exception as e:
            raise CustomException(e, sys) from e

    def start_data_transformation(
        self,
        data_ingestion_artifacts: DataIngestionArtifacts,
    ) -> DataTransformationArtifacts:
        logging.info("Entered start_data_transformation method")

        try:
            data_transformation = DataTransformation(
                data_ingestion_artifacts=data_ingestion_artifacts,
                data_transformation_config=self.data_transformation_config,
            )

            data_transformation_artifacts = (
                data_transformation.initiate_data_transformation()
            )

            logging.info("Exited start_data_transformation method")
            return data_transformation_artifacts

        except Exception as e:
            raise CustomException(e, sys) from e

    def start_model_trainer(
        self,
        data_transformation_artifacts: DataTransformationArtifacts,
    ) -> ModelTrainerArtifacts:
        logging.info("Entered start_model_trainer method")

        try:
            model_trainer = ModelTrainer(
                model_trainer_config=self.model_trainer_config,
                data_transformation_artifacts=data_transformation_artifacts,
            )

            model_trainer_artifacts = model_trainer.initiate_model_trainer()

            logging.info("Exited start_model_trainer method")
            return model_trainer_artifacts

        except Exception as e:
            raise CustomException(e, sys) from e

    def start_model_evaluation(
        self,
        model_trainer_artifacts: ModelTrainerArtifacts,
        data_transformation_artifacts: DataTransformationArtifacts,
    ) -> ModelEvaluationArtifacts:
        logging.info("Entered start_model_evaluation method")

        try:
            model_evaluation = ModelEvaluation(
                model_evaluation_config=self.model_evaluation_config,
                model_trainer_artifacts=model_trainer_artifacts,
                data_transformation_artifacts=data_transformation_artifacts,
            )

            model_evaluation_artifacts = (
                model_evaluation.initiate_model_evaluation()
            )

            logging.info("Exited start_model_evaluation method")
            return model_evaluation_artifacts

        except Exception as e:
            raise CustomException(e, sys) from e

    def start_model_pusher(
        self,
        model_trainer_artifacts: ModelTrainerArtifacts,
    ) -> ModelPusherArtifacts:
        logging.info("Entered start_model_pusher method")

        try:
            model_pusher = ModelPusher(
                model_pusher_config=self.model_pusher_config,
                model_trainer_artifacts=model_trainer_artifacts,
            )

            model_pusher_artifacts = model_pusher.initiate_model_pusher()

            logging.info("Exited start_model_pusher method")
            return model_pusher_artifacts

        except Exception as e:
            raise CustomException(e, sys) from e

    def run_pipeline(self):
        logging.info("Entered run_pipeline method")

        try:
            data_ingestion_artifacts = self.start_data_ingestion()

            data_transformation_artifacts = self.start_data_transformation(
                data_ingestion_artifacts=data_ingestion_artifacts
            )

            model_trainer_artifacts = self.start_model_trainer(
                data_transformation_artifacts=data_transformation_artifacts
            )

            model_evaluation_artifacts = self.start_model_evaluation(
                model_trainer_artifacts=model_trainer_artifacts,
                data_transformation_artifacts=data_transformation_artifacts,
            )

            if not model_evaluation_artifacts.is_model_accepted:
                logging.info(
                    "Trained model is not better than the existing best model. "
                    "Skipping model pusher."
                )
                logging.info("Exited run_pipeline method")
                return model_evaluation_artifacts

            model_pusher_artifacts = self.start_model_pusher(
                model_trainer_artifacts=model_trainer_artifacts
            )

            logging.info("Exited run_pipeline method")
            return model_pusher_artifacts

        except Exception as e:
            raise CustomException(e, sys) from e