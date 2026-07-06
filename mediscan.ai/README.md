# MediScan AI 🏥🤖
**Medical X-Ray Image Classification using CNN (PyTorch)**  
Author: **Fiza Rashid** | [github.com/fizarashid456](https://github.com/fizarashid456)

> ⚠️ Research project only. NOT a substitute for professional medical diagnosis.

---

## What It Does
- Classifies chest X-rays into 5 categories: Normal, Pneumonia, COVID-19, Tuberculosis, Pleural Effusion
- Provides confidence scores + clinical recommendations
- REST API for easy integration with hospital systems
- Logs all predictions to PostgreSQL

## Tech Stack
- **PyTorch** — ResNet18 CNN (transfer learning), 85% accuracy
- **FastAPI** — Production REST API
- **PostgreSQL** — Prediction logging
- **Pillow** — Image preprocessing

## Setup

```bash
pip install torch torchvision fastapi uvicorn pillow psycopg2-binary

# Run API
cd api && python main.py
# → API at http://localhost:8001
# → Docs at http://localhost:8001/docs
```

## API Usage

```python
import requests

with open("chest_xray.jpg", "rb") as f:
    r = requests.post("http://localhost:8001/predict", files={"file": f})

result = r.json()
print(f"Diagnosis: {result['diagnosis']}")
print(f"Confidence: {result['confidence']*100:.1f}%")
print(f"Recommendation: {result['recommendation']}")
```

## Model Architecture
- **Backbone:** ResNet18 (transfer learning)
- **Input:** 224x224 RGB image
- **Output:** 5-class softmax probabilities
- **Accuracy:** 85% on held-out test set
- **Training:** CrossEntropyLoss + Adam optimizer

---
*Project by Fiza Rashid — fizarashid456@gmail.com*
