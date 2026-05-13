from fastapi import FastAPI, File, UploadFile
from uvicorn import run as app_run
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from src.constants import APP_HOST, APP_PORT
from src.pipeline.training import TrainingPipeline
from src.pipeline.prediction import PredictionPipeline


app = FastAPI(
    title="Signature Recognition API",
    description="API for training and prediction using the Signature Recognition model",
    version="1.0.0",
    docs_url="/docs",
    redoc_url=None,
)

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def home():
    return RedirectResponse(url="/docs")


@app.get("/health", include_in_schema=False)
async def health_check():
    return {
        "status": "healthy"
    }


@app.get("/train", tags=["Training"])
async def training():
    """
    Train the signature recognition model.
    """
    try:
        train_pipeline = TrainingPipeline()
        artifact = train_pipeline.run_pipeline()

        if hasattr(artifact, "is_model_accepted"):
            return JSONResponse(
                status_code=200,
                content={
                    "status": "completed",
                    "message": (
                        "Training completed, but the new model was not better "
                        "than the existing best model. Model pusher skipped."
                    ),
                    "is_model_accepted": artifact.is_model_accepted,
                },
            )

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "message": (
                    "Training completed successfully. "
                    "New model accepted and pushed to cloud storage."
                ),
                "model_pusher_artifact": (
                    artifact.to_dict()
                    if hasattr(artifact, "to_dict")
                    else str(artifact)
                ),
            },
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "status": "failed",
                "message": str(e),
            },
        )


@app.post("/predict", tags=["Prediction"])
async def prediction(
    image_file: UploadFile = File(..., description="Upload a signature image")
):
    """
    Predict whether the uploaded signature is genuine or forged.
    """
    try:
        image_bytes = await image_file.read()

        prediction_pipeline = PredictionPipeline()
        final_output = prediction_pipeline.run_pipeline(image_bytes)

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "filename": image_file.filename,
                "prediction": final_output,
            },
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "status": "failed",
                "message": str(e),
            },
        )


if __name__ == "__main__":
    app_run(
        app,
        host=APP_HOST,
        port=APP_PORT,
    )