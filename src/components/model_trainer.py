import os
import sys
import torch
import torch.nn as nn

from tqdm import tqdm
from torchvision import models
from torch.utils.data import DataLoader

from src.logger import logging
from src.constants import DEVICE
from src.exception import CustomException
from src.utils.main_utils import load_object
from src.entity.config_entity import ModelTrainerConfig
from src.entity.artifact_entity import (
    DataTransformationArtifacts,
    ModelTrainerArtifacts
)


class ModelTrainer:
    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifacts: DataTransformationArtifacts
    ):
        self.model_trainer_config = model_trainer_config
        self.data_transformation_artifacts = data_transformation_artifacts

        self.learning_rate = self.model_trainer_config.LR
        self.epochs = self.model_trainer_config.EPOCHS
        self.batch_size = self.model_trainer_config.BATCH_SIZE
        self.num_workers = self.model_trainer_config.NUM_WORKERS

    def train(self, model, criterion, optimizer, train_dataloader, valid_dataloader):
        """
        Trains the model for one epoch and validates it.
        """
        try:
            total_train_loss = 0.0
            total_valid_loss = 0.0

            model.train()

            with tqdm(train_dataloader, unit="batch", leave=False) as pbar:
                pbar.set_description("training")

                for images, idxs in pbar:
                    images = images.to(DEVICE, non_blocking=True)
                    idxs = idxs.to(DEVICE, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)

                    outputs = model(images)
                    loss = criterion(outputs, idxs)

                    loss.backward()
                    optimizer.step()

                    total_train_loss += loss.item()

            model.eval()

            with torch.no_grad():
                with tqdm(valid_dataloader, unit="batch", leave=False) as pbar:
                    pbar.set_description("validation")

                    for images, idxs in pbar:
                        images = images.to(DEVICE, non_blocking=True)
                        idxs = idxs.to(DEVICE, non_blocking=True)

                        outputs = model(images)
                        loss = criterion(outputs, idxs)

                        total_valid_loss += loss.item()

            train_loss = total_train_loss / len(train_dataloader)
            valid_loss = total_valid_loss / len(valid_dataloader)

            print(
                f"Train loss: {train_loss:.4f} | "
                f"Validation loss: {valid_loss:.4f}"
            )

            return train_loss, valid_loss

        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_model_trainer(self) -> ModelTrainerArtifacts:
        """
        Initiates the model training process.
        """
        try:
            logging.info("Entered initiate_model_trainer method")

            train_dataset = load_object(
                self.data_transformation_artifacts.train_transformed_object
            )
            valid_dataset = load_object(
                self.data_transformation_artifacts.valid_transformed_object
            )

            logging.info("Loaded datasets from data transformation artifacts")

            train_loader = DataLoader(
                train_dataset,
                shuffle=True,
                batch_size=self.batch_size,
                num_workers=self.num_workers
            )

            valid_loader = DataLoader(
                valid_dataset,
                shuffle=False,
                batch_size=self.batch_size,
                num_workers=self.num_workers
            )

            logging.info("Loaded train and validation dataloaders")

            model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            logging.info("Loaded pretrained ResNet34 model")

            model.fc = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(
                    model.fc.in_features,
                    self.data_transformation_artifacts.classes
                )
            )

            logging.info("Updated final layer of pretrained model")

            model = model.to(DEVICE)

            criterion = nn.CrossEntropyLoss()
            logging.info("CrossEntropyLoss function is used")

            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=self.learning_rate,
                momentum=0.9
            )

            logging.info("SGD optimizer is used")
            logging.info("Model training started")

            for epoch in range(self.epochs):
                logging.info(f"Model training at epoch: {epoch + 1}")
                print(f"Epoch {epoch + 1}/{self.epochs}")

                self.train(
                    model,
                    criterion,
                    optimizer,
                    train_loader,
                    valid_loader
                )

            logging.info("Model training completed")

            os.makedirs(
                self.model_trainer_config.MODEL_TRAINER_ARTIFACTS_DIR,
                exist_ok=True
            )

            torch.save(model, self.model_trainer_config.TRAINED_MODEL_PATH)

            logging.info(
                f"Saved trained model at "
                f"{self.model_trainer_config.TRAINED_MODEL_PATH}"
            )

            model_trainer_artifacts = ModelTrainerArtifacts(
                trained_model_path=self.model_trainer_config.TRAINED_MODEL_PATH
            )

            logging.info(f"Model trainer artifact: {model_trainer_artifacts}")
            logging.info("Exited initiate_model_trainer method")

            return model_trainer_artifacts

        except Exception as e:
            raise CustomException(e, sys) from e