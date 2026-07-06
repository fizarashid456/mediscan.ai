"""
MediScan AI — Medical X-ray Image Classification
Author: Fiza Rashid | github.com/fizarashid456
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model.classifier import XRayClassifier
from api.db import log_prediction
import numpy as np
from PIL import Image
import io, base64, uvicorn

app = FastAPI(
    title="MediScan AI API",
    description="Medical X-ray anomaly detection using CNN (PyTorch)",
    version="1.0.0"
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

classifier = XRayClassifier(model_path='model/mediscan_cnn.pt')

CLASSES = ['Normal', 'Pneumonia', 'COVID-19', 'Tuberculosis', 'Pleural Effusion']

class PredictionResponse(BaseModel):
    diagnosis: str
    confidence: float
    all_scores: dict
    recommendation: str
    disclaimer: str

def get_recommendation(diagnosis: str, confidence: float) -> str:
    recs = {
        'Normal':            'No anomaly detected. Routine follow-up as advised by your physician.',
        'Pneumonia':         'Possible pneumonia detected. Immediate consultation with a pulmonologist recommended.',
        'COVID-19':          'Patterns consistent with COVID-19. Follow isolation protocols and consult a physician immediately.',
        'Tuberculosis':      'Possible TB patterns detected. Sputum culture test and specialist consultation required.',
        'Pleural Effusion':  'Fluid accumulation patterns detected. Urgent medical evaluation recommended.',
    }
    if confidence < 0.7:
        return "Low confidence prediction. Please consult a radiologist for manual review."
    return recs.get(diagnosis, "Please consult a qualified medical professional.")

@app.get("/")
def root():
    return {"message": "MediScan AI is running", "version": "1.0.0"}

@app.post("/predict", response_model=PredictionResponse)
async def predict_xray(file: UploadFile = File(...)):
    """Upload an X-ray image and get AI diagnosis."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file (JPEG/PNG).")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    scores = classifier.predict(image)
    diagnosis = CLASSES[np.argmax(scores)]
    confidence = float(np.max(scores))

    all_scores = {cls: round(float(score), 4) for cls, score in zip(CLASSES, scores)}

    log_prediction(
        filename=file.filename,
        diagnosis=diagnosis,
        confidence=confidence,
        all_scores=all_scores
    )

    return PredictionResponse(
        diagnosis=diagnosis,
        confidence=round(confidence, 4),
        all_scores=all_scores,
        recommendation=get_recommendation(diagnosis, confidence),
        disclaimer="⚠️ This is an AI research tool only. NOT a substitute for professional medical diagnosis."
    )

@app.get("/history")
def get_prediction_history(limit: int = 20):
    """Get recent prediction history."""
    from api.db import get_history
    return {"predictions": get_history(limit=limit)}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
