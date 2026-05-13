# signature-recognition

PyTorch-based signature recognition project with a pipeline skeleton for pulling
the dataset from Google Cloud Storage.

## Run the Pipeline

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python main.py
```

The current pipeline only performs data ingestion. It expects this object to be
downloadable:

```text
gs://sig-reco/dataset.zip
```

## Google Cloud Access

If `python main.py` fails with `401 Anonymous caller does not have
storage.objects.get access`, the bucket or object is private and your local
Google Cloud CLI is not authenticated with an account that can read it.

Authenticate with one of these options:

```powershell
gcloud auth login
gcloud config set project <your-project-id>
```

If `gcloud auth login` fails with a Windows permission error under
`C:\Users\<you>\AppData\Roaming\gcloud`, use a fresh project-local gcloud config:

```powershell
$env:CLOUDSDK_CONFIG = "D:\signatureRecognition\.gcloud"
gcloud auth login
gcloud config set project <your-project-id>
python main.py
```

or with a service account:

```powershell
gcloud auth activate-service-account --key-file path\to\service-account.json
```

The authenticated account needs `storage.objects.get` permission on
`gs://sig-reco/dataset.zip`, usually via the `Storage Object Viewer` role. If
the bucket belongs to someone else, ask the bucket owner to grant access or make
the object public.
