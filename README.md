# Signature Recognition API

A Dockerized FastAPI application for signature recognition using a PyTorch deep learning model.

The project supports:

- Training a signature recognition model
- Comparing new model performance with the existing best model
- Pushing the accepted model to Google Cloud Storage
- Running predictions through a FastAPI `/predict` endpoint
- Docker deployment
- Google Cloud Run deployment

---

## Live API

Deployed on Google Cloud Run:

```text
https://signature-recognition-1035798192189.asia-south1.run.app
```

Swagger UI:

```text
https://signature-recognition-1035798192189.asia-south1.run.app/docs
```

---

## Project Structure

```text
signatureRecognition/
├── main.py
├── app.py
├── requirements.txt
├── Dockerfile
├── setup.py
├── config/
│   └── config.yaml
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   ├── model_evaluation.py
│   │   └── model_pusher.py
│   ├── configurations/
│   │   └── gcloud_syncer.py
│   ├── constants/
│   │   └── __init__.py
│   ├── entity/
│   │   ├── config_entity.py
│   │   └── artifact_entity.py
│   ├── exception/
│   │   └── __init__.py
│   ├── logger/
│   │   └── __init__.py
│   ├── pipeline/
│   │   ├── training.py
│   │   └── prediction.py
│   └── utils/
│       └── main_utils.py
├── notebook/
│   └── data/
├── artifacts/
└── logs/
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Redirects to Swagger UI |
| GET | `/docs` | Swagger API documentation |
| GET | `/health` | Health check endpoint |
| GET | `/train` | Runs training pipeline |
| POST | `/predict` | Upload a signature image and get prediction |

---

## Model Labels

The prediction output uses these labels:

```text
Forged
Original
```

---

## Google Cloud Storage

The project uses Google Cloud Storage for dataset/model storage.

Current bucket:

```text
gs://sig-reco
```

Expected files:

```text
gs://sig-reco/dataset.zip
gs://sig-reco/model.pt
```

---

## Local Setup

### 1. Clone the repository

```powershell
git clone https://github.com/lokesh913/signature-recognition.git
cd signature-recognition
```

### 2. Create and activate virtual environment

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Authenticate with Google Cloud

```powershell
gcloud auth login
gcloud config set project vaulted-algebra-495600-a0
```

If local GCS access fails, run:

```powershell
gcloud auth application-default login
```

---

## Run Locally

```powershell
python main.py
```

Open:

```text
http://127.0.0.1:8000/
```

It redirects to:

```text
http://127.0.0.1:8000/docs
```

---

## Run with Docker Locally

### 1. Build image

```powershell
docker build -t signature-recognition .
```

### 2. Run container

```powershell
docker run --shm-size=4g -p 8000:8000 -e PORT=8000 signature-recognition
```

Open:

```text
http://localhost:8000/
```

It redirects to:

```text
http://localhost:8000/docs
```

---

## Training

Training can be triggered from Swagger UI:

```text
GET /train
```

Local Docker training may need shared memory:

```powershell
docker run --shm-size=4g -p 8000:8000 -e PORT=8000 signature-recognition
```

The training pipeline:

1. Downloads dataset from GCS
2. Transforms image data
3. Trains the PyTorch model
4. Evaluates against the existing best model
5. Pushes the accepted model to GCS

---

## Prediction

Use Swagger UI:

```text
POST /predict
```

Upload a signature image file.

Example response:

```json
{
  "status": "success",
  "filename": "sample.png",
  "prediction": "Original"
}
```

---

## Docker Image Deployment to GCP

### 1. Set variables

```powershell
$PROJECT_ID="vaulted-algebra-495600-a0"
$REGION="asia-south1"
$REPO="signature-repo"
$IMAGE="signature-recognition"
$SERVICE="signature-recognition"
```

### 2. Enable required services

```powershell
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
```

### 3. Create Artifact Registry repository

```powershell
gcloud artifacts repositories create signature-repo `
  --repository-format=docker `
  --location=asia-south1 `
  --description="Signature recognition Docker images"
```

### 4. Configure Docker authentication

```powershell
gcloud auth configure-docker asia-south1-docker.pkg.dev
```

### 5. Tag image

```powershell
docker tag signature-recognition asia-south1-docker.pkg.dev/vaulted-algebra-495600-a0/signature-repo/signature-recognition:latest
```

### 6. Push image

```powershell
docker push asia-south1-docker.pkg.dev/vaulted-algebra-495600-a0/signature-repo/signature-recognition:latest
```

---

## Cloud Run Deployment

### 1. Create service account

```powershell
gcloud iam service-accounts create signature-api-sa `
  --display-name="Signature Recognition API Service Account"
```

### 2. Give service account access to GCS bucket

```powershell
gcloud storage buckets add-iam-policy-binding gs://sig-reco `
  --member="serviceAccount:signature-api-sa@vaulted-algebra-495600-a0.iam.gserviceaccount.com" `
  --role="roles/storage.objectViewer"
```

### 3. Deploy to Cloud Run

```powershell
gcloud run deploy signature-recognition `
  --image asia-south1-docker.pkg.dev/vaulted-algebra-495600-a0/signature-repo/signature-recognition:latest `
  --region asia-south1 `
  --platform managed `
  --allow-unauthenticated `
  --memory 4Gi `
  --cpu 2 `
  --timeout 3600 `
  --port 8080 `
  --service-account signature-api-sa@vaulted-algebra-495600-a0.iam.gserviceaccount.com `
  --set-env-vars "APP_HOST=0.0.0.0,AUTO_OPEN_BROWSER=false"
```

Important: keep `--set-env-vars` inside quotes in PowerShell.

---

## Cloud Run Notes

Cloud Run provides the runtime port through the `PORT` environment variable.

The app reads:

```python
APP_PORT = int(os.getenv("PORT", os.getenv("APP_PORT", 8000)))
```

So locally it can run on `8000`, while Cloud Run can run on `8080`.

For production, use Cloud Run mainly for:

```text
POST /predict
```

Avoid running heavy model training through `/train` on Cloud Run unless memory, timeout, and GCS write permissions are configured properly.

---

## GitHub Push Commands

```powershell
git status
git add .
git commit -m "Update README with Docker and GCP deployment steps"
git push origin main
```

---

## Files Ignored from GitHub

The following should not be pushed:

```text
.venv/
.gcloud/
artifacts/
logs/
notebook/data/
__pycache__/
*.pt
*.pth
*.pkl
*.json
```

Model files should be stored in Google Cloud Storage, not GitHub.

---

## Current Status

```text
GitHub repository: https://github.com/lokesh913/signature-recognition
Docker image: asia-south1-docker.pkg.dev/vaulted-algebra-495600-a0/signature-repo/signature-recognition:latest
Cloud Run URL: https://signature-recognition-1035798192189.asia-south1.run.app
GCS bucket: gs://sig-reco
```
