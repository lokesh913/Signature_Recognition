import os
import sys

import torch
from PIL import Image
from torchvision import transforms

from src.constants import *
from src.logger import logging
from src.exception import CustomException
from src.utils.main_utils import read_yaml_file
from src.configurations.gcloud_syncer import GCloudSync


class PredictionPipeline:
    def __init__(self):
        self.gcloud = GCloudSync()
        self.config = read_yaml_file(CONFIG_PATH)

        self.img_size = self.config["data_transformation_config"]["img_size"]

        self.mean = self.config["data_transformation_config"].get(
            "mean",
            [0.485, 0.456, 0.406],
        )

        self.std = self.config["data_transformation_config"].get(
            "std",
            [0.229, 0.224, 0.225],
        )

        self.label_names = self.config.get("prediction_pipeline_config", {}).get(
            "label_names",
            None,
        )

    def image_loader(self, image_bytes):
        """
        Loads byte image and saves it locally.
        """
        logging.info("Entered image_loader method of PredictionPipeline class")

        try:
            input_image_path = self.config["prediction_pipeline_config"]["input_image"]

            input_image_dir = os.path.dirname(input_image_path)

            if input_image_dir != "":
                os.makedirs(input_image_dir, exist_ok=True)

            with open(input_image_path, "wb") as f:
                f.write(image_bytes)

            logging.info(f"Image saved to {input_image_path}")

            image = Image.open(input_image_path).convert("RGB")

            logging.info("Exited image_loader method of PredictionPipeline class")
            return image

        except Exception as e:
            raise CustomException(e, sys) from e

    def get_model_from_gcloud(self) -> str:
        """
        Fetches the best model from gcloud.
        """
        logging.info("Entered get_model_from_gcloud method of PredictionPipeline class")

        try:
            predict_model_path = os.path.join(
                os.getcwd(),
                "artifacts",
                "PredictModel",
            )

            os.makedirs(predict_model_path, exist_ok=True)

            prediction_config = self.config["prediction_pipeline_config"]

            bucket_name = prediction_config["bucket_name"]
            model_name = prediction_config["model_name"]

            self.gcloud.sync_file_from_gcloud(
                bucket_name,
                model_name,
                predict_model_path,
            )

            best_model_path = os.path.join(
                predict_model_path,
                model_name,
            )

            if not os.path.isfile(best_model_path):
                raise FileNotFoundError(
                    f"Model file not found after download: {best_model_path}"
                )

            logging.info(
                f"Exited get_model_from_gcloud method with path: {best_model_path}"
            )

            return best_model_path

        except Exception as e:
            raise CustomException(e, sys) from e

    def get_class_name(self, predicted_index: int) -> str:
        """
        Returns class name from config if available.
        Otherwise returns class index as class_0, class_1, etc.
        """
        try:
            if self.label_names is not None:
                if predicted_index < len(self.label_names):
                    return self.label_names[predicted_index]

            return f"class_{predicted_index}"

        except Exception:
            return f"class_{predicted_index}"

    def prediction(self, best_model_path: str, image):
        """
        Preprocesses image and returns prediction result.
        """
        logging.info("Entered prediction method of PredictionPipeline class")

        try:
            logging.info("Loading best model")

            model = torch.load(
                best_model_path,
                map_location=DEVICE,
                weights_only=False,
            )

            model.eval()

            logging.info("Preprocessing image")

            preprocess = transforms.Compose(
                [
                    transforms.Resize((self.img_size, self.img_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=self.mean, std=self.std),
                ]
            )

            image = preprocess(image)
            image = image.unsqueeze(0).to(DEVICE)

            logging.info("Making prediction")

            with torch.no_grad():
                logits = model(image)
                probs = torch.softmax(logits, dim=1)

                confidence_score, pred_label = torch.max(probs, dim=1)

            predicted_index = pred_label.item()
            predicted_class_name = self.get_class_name(predicted_index)
            confidence = confidence_score.item()

            prediction_result = {
                "predicted_class_index": predicted_index,
                "predicted_class_name": predicted_class_name,
                "confidence": round(confidence, 4),
            }

            logging.info(f"Prediction result: {prediction_result}")

            return prediction_result

        except Exception as e:
            raise CustomException(e, sys) from e

    def run_pipeline(self, data):
        """
        Main entry point to execute the prediction pipeline.
        """
        logging.info("Entered run_pipeline method of PredictionPipeline class")

        try:
            image = self.image_loader(data)

            best_model_path = self.get_model_from_gcloud()

            prediction_result = self.prediction(
                best_model_path=best_model_path,
                image=image,
            )

            logging.info("Exited run_pipeline method of PredictionPipeline class")

            return prediction_result

        except Exception as e:
            raise CustomException(e, sys) from e