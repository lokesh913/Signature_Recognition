import os
import sys

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.logger import logging
from src.constants import DEVICE
from src.exception import CustomException
from src.utils.main_utils import load_object
from src.configurations.gcloud_syncer import GCloudSync

from src.entity.config_entity import ModelEvaluationConfig
from src.entity.artifact_entity import (
    ModelTrainerArtifacts,
    DataTransformationArtifacts,
    ModelEvaluationArtifacts,
)


class ModelEvaluation:
    def __init__(
        self,
        model_evaluation_config: ModelEvaluationConfig,
        model_trainer_artifacts: ModelTrainerArtifacts,
        data_transformation_artifacts: DataTransformationArtifacts,
    ):
        self.model_evaluation_config = model_evaluation_config
        self.model_trainer_artifacts = model_trainer_artifacts
        self.data_transformation_artifacts = data_transformation_artifacts
        self.gcloud = GCloudSync()

    def get_best_model_from_gcloud(self) -> str:
        logging.info(
            "Entered get_best_model_from_gcloud method of ModelEvaluation class"
        )

        os.makedirs(
            self.model_evaluation_config.BEST_MODEL_DIR,
            exist_ok=True,
        )

        bucket_name = self.model_evaluation_config.BUCKET_NAME

        if bucket_name is None or str(bucket_name).lower() == "none" or bucket_name == "":
            logging.info(
                "BUCKET_NAME is not configured. Skipping gcloud best model download."
            )
            return ""

        try:
            self.gcloud.sync_file_from_gcloud(
                bucket_name,
                self.model_evaluation_config.MODEL_NAME,
                self.model_evaluation_config.BEST_MODEL_DIR,
            )

            best_model_path = os.path.join(
                self.model_evaluation_config.BEST_MODEL_DIR,
                self.model_evaluation_config.MODEL_NAME,
            )

            logging.info(
                "Exited get_best_model_from_gcloud method of ModelEvaluation class"
            )

            return best_model_path

        except Exception as e:
            error_message = str(e)

            if (
                "matched no objects or files" in error_message
                or "No URLs matched" in error_message
                or "not found" in error_message.lower()
                or "404" in error_message
            ):
                logging.info(
                    "No existing best model found in gcloud. "
                    "This is expected on the first run."
                )
                return ""

            raise CustomException(e, sys) from e

    def evaluate(self, model, criterion, test_dataloader) -> float:
        logging.info("Entered evaluate method of ModelEvaluation class")

        try:
            total_test_loss = 0.0

            model.eval()

            with torch.no_grad():
                with tqdm(test_dataloader, unit="batch", leave=False) as pbar:
                    pbar.set_description("testing")

                    for images, idxs in pbar:
                        images = images.to(DEVICE, non_blocking=True)
                        idxs = idxs.to(DEVICE, non_blocking=True)

                        output = model(images)
                        loss = criterion(output, idxs)

                        total_test_loss += loss.item()

            test_loss = total_test_loss / len(test_dataloader)

            print(f"Test loss: {test_loss:.4f}")

            logging.info("Exited evaluate method of ModelEvaluation class")
            return test_loss

        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_model_evaluation(self) -> ModelEvaluationArtifacts:
        logging.info("Entered initiate_model_evaluation method")

        try:
            logging.info("Loading test data for model evaluation")

            test_dataset = load_object(
                self.data_transformation_artifacts.test_transformed_object
            )

            test_loader = DataLoader(
                test_dataset,
                shuffle=False,
                batch_size=self.model_evaluation_config.BATCH_SIZE,
                num_workers=self.model_evaluation_config.NUM_WORKERS,
            )

            criterion = torch.nn.CrossEntropyLoss()

            logging.info("Loading currently trained model")

            trained_model = torch.load(
                self.model_trainer_artifacts.trained_model_path,
                map_location=DEVICE,
                weights_only=False,
            )

            trained_model.eval()

            trained_model_loss = self.evaluate(
                trained_model,
                criterion,
                test_loader,
            )

            logging.info("Fetching best model from gcloud storage")

            best_model_path = self.get_best_model_from_gcloud()

            if best_model_path == "" or not os.path.isfile(best_model_path):
                is_model_accepted = True

                logging.info(
                    "Best model is not available. Currently trained model is accepted."
                )

            else:
                logging.info("Loading best model fetched from gcloud storage")

                best_model = torch.load(
                    best_model_path,
                    map_location=DEVICE,
                    weights_only=False,
                )

                best_model.eval()

                best_model_loss = self.evaluate(
                    best_model,
                    criterion,
                    test_loader,
                )

                logging.info("Comparing best_model_loss and trained_model_loss")

                if best_model_loss > trained_model_loss:
                    is_model_accepted = True
                    logging.info("Currently trained model accepted")
                else:
                    is_model_accepted = False
                    logging.info("Currently trained model not accepted")

            model_evaluation_artifacts = ModelEvaluationArtifacts(
                is_model_accepted=is_model_accepted
            )

            logging.info("Exited initiate_model_evaluation method")

            return model_evaluation_artifacts

        except Exception as e:
            raise CustomException(e, sys) from e