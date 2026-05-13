import sys

from src.logger import logging
from src.exception import CustomException
from src.configurations.gcloud_syncer import GCloudSync
from src.entity.config_entity import ModelPusherConfig
from src.entity.artifact_entity import (
    ModelTrainerArtifacts,
    ModelPusherArtifacts,
)


class ModelPusher:
    def __init__(
        self,
        model_pusher_config: ModelPusherConfig,
        model_trainer_artifacts: ModelTrainerArtifacts,
    ):
        """
        :param model_pusher_config: Configuration for model pusher
        :param model_trainer_artifacts: Output reference of model trainer artifact stage
        """
        self.model_pusher_config = model_pusher_config
        self.model_trainer_artifacts = model_trainer_artifacts
        self.gcloud = GCloudSync()

    def initiate_model_pusher(self) -> ModelPusherArtifacts:
        """
        Method Name : initiate_model_pusher
        Description : This method uploads the accepted model to Google Cloud Storage.

        Output : ModelPusherArtifacts
        """
        logging.info("Entered initiate_model_pusher method of ModelPusher class")

        try:
            bucket_name = self.model_pusher_config.BUCKET_NAME

            if bucket_name is None or str(bucket_name).lower() == "none" or bucket_name == "":
                raise ValueError(
                    "BUCKET_NAME is not configured for model pusher. "
                    "Please set model_pusher_config.bucket_name in config/config.yaml."
                )

            logging.info("Uploading the model to gcloud storage")

            self.gcloud.sync_file_to_gcloud(
                bucket_name,
                self.model_trainer_artifacts.trained_model_path,
            )

            logging.info("Uploaded best model to gcloud storage")
            logging.info("Saving the model pusher artifacts")

            model_pusher_artifact = ModelPusherArtifacts(
                bucket_name=bucket_name
            )

            logging.info("Exited initiate_model_pusher method of ModelPusher class")

            return model_pusher_artifact

        except Exception as e:
            raise CustomException(e, sys) from e