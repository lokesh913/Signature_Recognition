import os
import shutil
import subprocess
import sys

from src.exception import CustomException


class GCloudSync:
    def _storage_command(self, source: str, destination: str) -> list[str]:
        gcloud_path = shutil.which("gcloud")
        if gcloud_path:
            return [gcloud_path, "storage", "cp", source, destination]

        gsutil_path = shutil.which("gsutil")
        if gsutil_path:
            return [gsutil_path, "cp", source, destination]

        raise RuntimeError(
            "Neither 'gcloud' nor 'gsutil' was found. Install Google Cloud CLI "
            "and authenticate before running data ingestion."
        )

    def _run_copy(self, source: str, destination: str) -> None:
        command = self._storage_command(source, destination)
        env = os.environ.copy()
        local_gcloud_config = os.path.join(os.getcwd(), ".gcloud")
        if "CLOUDSDK_CONFIG" not in env and os.path.isdir(local_gcloud_config):
            env["CLOUDSDK_CONFIG"] = local_gcloud_config

        result = subprocess.run(command, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            output = "\n".join(
                part.strip()
                for part in (result.stderr, result.stdout)
                if part and part.strip()
            )
            raise RuntimeError(
                f"Cloud storage copy failed with exit code {result.returncode}: "
                f"{' '.join(command)}\n{output}"
            )

    def sync_file_from_gcloud(self, gcp_bucket_url, filename, destination):
        """
        param gcp_bucket_url : GCP bucket url
        param filepath: filepath
        param destination: where to store
        """
        try:
            os.makedirs(destination, exist_ok=True)
            source = f"gs://{gcp_bucket_url}/{filename}"
            self._run_copy(source, destination)
        except Exception as e:
            raise CustomException(e, sys) from e

    def sync_file_to_gcloud(self, gcp_bucket_url, filepath):
        """
        param gcp_bucket_url : GCP bucket url
        param filepath: filepath
        """
        try:
            destination = f"gs://{gcp_bucket_url}/"
            self._run_copy(filepath, destination)
        except Exception as e:
            raise CustomException(e, sys) from e
