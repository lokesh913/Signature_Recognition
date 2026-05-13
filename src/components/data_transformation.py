import os
import sys
import torch

from torchvision import datasets
from torchvision import transforms as T

from src.logger import logging
from src.exception import CustomException
from src.utils.main_utils import save_object
from src.entity.config_entity import DataTransformationConfig
from src.entity.artifact_entity import (
    DataIngestionArtifacts,
    DataTransformationArtifacts,
)


class DataTransformation:
    def __init__(
        self,
        data_transformation_config: DataTransformationConfig,
        data_ingestion_artifacts: DataIngestionArtifacts,
    ):
        """
        :param data_transformation_config: Configuration for data transformation
        :param data_ingestion_artifacts: Artifacts from data ingestion
        """
        self.data_transformation_config = data_transformation_config
        self.data_ingestion_artifacts = data_ingestion_artifacts

        self.std = self.data_transformation_config.STD
        self.mean = self.data_transformation_config.MEAN
        self.img_size = self.data_transformation_config.IMG_SIZE
        self.degree_n = self.data_transformation_config.DEGREE_N
        self.degree_p = self.data_transformation_config.DEGREE_P
        self.train_ratio = self.data_transformation_config.TRAIN_RATIO
        self.valid_ratio = self.data_transformation_config.VALID_RATIO

    def get_transform_data(self):
        """
        Creates a PyTorch transform pipeline for image preprocessing.

        :return: torchvision.transforms.Compose object
        """
        try:
            logging.info("Entered get_transform_data method")

            data_transform = T.Compose(
                [
                    T.Resize(size=(self.img_size, self.img_size)),
                    T.RandomRotation(degrees=(self.degree_n, self.degree_p)),
                    T.ToTensor(),
                    T.Normalize(mean=self.mean, std=self.std),
                ]
            )

            logging.info("Exited get_transform_data method")
            return data_transform

        except Exception as e:
            raise CustomException(e, sys) from e

    def split_data(self, dataset, total_count):
        """
        Splits dataset into train, validation, and test datasets.

        :param dataset: Complete dataset
        :param total_count: Total number of records
        :return: train_data, valid_data, test_data
        """
        try:
            logging.info("Entered split_data method")

            train_count = int(self.train_ratio * total_count)
            valid_count = int(self.valid_ratio * total_count)
            test_count = total_count - train_count - valid_count

            train_data, valid_data, test_data = torch.utils.data.random_split(
                dataset,
                [train_count, valid_count, test_count],
            )

            logging.info("Exited split_data method")
            return train_data, valid_data, test_data

        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_data_transformation(self) -> DataTransformationArtifacts:
        """
        Initiates the data transformation process.

        :return: DataTransformationArtifacts
        """
        try:
            logging.info("Entered initiate_data_transformation method")

            dataset = datasets.ImageFolder(
                self.data_ingestion_artifacts.dataset_path,
                transform=self.get_transform_data(),
            )

            total_count = len(dataset)
            logging.info(f"Total number of records: {total_count}")

            classes = len(os.listdir(self.data_ingestion_artifacts.dataset_path))
            logging.info(f"Total number of classes: {classes}")

            train_dataset, valid_dataset, test_dataset = self.split_data(
                dataset, total_count
            )

            logging.info("Split dataset into train, validation, and test datasets")

            save_object(
                self.data_transformation_config.TRAIN_TRANSFORM_OBJECT_FILE_PATH,
                train_dataset,
            )
            save_object(
                self.data_transformation_config.VALID_TRANSFORM_OBJECT_FILE_PATH,
                valid_dataset,
            )
            save_object(
                self.data_transformation_config.TEST_TRANSFORM_OBJECT_FILE_PATH,
                test_dataset,
            )

            logging.info("Saved transformed train, validation, and test objects")

            data_transformation_artifact = DataTransformationArtifacts(
                train_transformed_object=(
                    self.data_transformation_config.TRAIN_TRANSFORM_OBJECT_FILE_PATH
                ),
                valid_transformed_object=(
                    self.data_transformation_config.VALID_TRANSFORM_OBJECT_FILE_PATH
                ),
                test_transformed_object=(
                    self.data_transformation_config.TEST_TRANSFORM_OBJECT_FILE_PATH
                ),
                classes=classes,
            )

            logging.info(
                f"Data transformation artifact: {data_transformation_artifact}"
            )
            logging.info("Exited initiate_data_transformation method")

            return data_transformation_artifact

        except Exception as e:
            raise CustomException(e, sys) from e