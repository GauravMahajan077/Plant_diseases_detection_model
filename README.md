# 🌿 Plant Disease & Symptom Detector

![API Version](https://img.shields.io/badge/version-1.0.0-green)
![Python](https://img.shields.io/badge/python-3.9+-blue)
![TensorFlow](https://img.shields.io/badge/tensorflow-2.10+-orange)
![Flask](https://img.shields.io/badge/flask-2.0+-lightgrey)

An advanced, deployment-ready image classification pipeline built with TensorFlow and Keras. This project uses a fine-tuned **EfficientNetB2** model to identify 14 different plant health conditions and diseases, with a specialized focus on real-world accuracy for medicinal, Ayurvedic, and agricultural plants.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the server
python app.py

# 3. Open browser
# → http://localhost:5000
```

---

## ✨ Features

- **Two-Stage Transfer Learning** — Frozen EfficientNetB2 base with microscopic learning rate (`1e-5`) fine-tuning
- **Mixed Precision Training** — Optimized for Kaggle P100/T4 GPUs using `mixed_float16`
- **Heavy Augmentation** — Simulates bad camera angles, harsh sunlight, and deep shadows
- **14 Disease Classes** — Including early_blight, late_blight, powdery_mildew, bacterial_spot, rust, mosaic_virus, and more
- **Top-N Predictions** — Returns all 14 predictions sorted by confidence
- **Treatment Advice** — Provides actionable recommendations for each detected disease
- **CORS Enabled** — Ready for cross-origin web requests
- **Web UI** — Drag-and-drop image upload with instant results

---

## 📁 Project Structure

```
plant-diseases-detector/
├── app.py                    # Flask API backend
├── index.html                # Web UI interface
├── best_model.keras          # Trained EfficientNetB2 model
├── class_names.txt           # 14 disease class labels
├── requirements.txt          # Python dependencies
├── test_local.py             # Local CLI testing script
└── README.md                 # This file
```

---

## 🔌 API Endpoints

### `GET /`

Serves the web interface.

**Response:** HTML page with disease detector UI

---

### `POST /predict`

Identify plant disease from a base64-encoded image.

**Request:**
- Method: `POST`
- Content-Type: `application/json`
- Body: `{"image": "<base64_string>"}`

**Example (curl):**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"image": "'"$(base64 -w0 plant.jpg)"'"}'
```

**Success Response (200):**
```json
{
  "disease": "early_blight",
  "confidence": 87.5,
  "info": "Fungal disease - apply neem oil",
  "all_predictions": [
    {"disease": "early_blight", "confidence": 87.5},
    {"disease": "late_blight", "confidence": 8.2},
    {"disease": "healthy", "confidence": 2.1}
  ]
}
```

**Error Responses:**

| Status | Error |
|--------|-------|
| 400 | `"No image provided"` |
| 400 | `"Invalid image data. Please upload a valid image."` |
| 500 | `"Server error: <error_message>"` |

---

### `GET /health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy"
}
```

---

## 🗂️ Supported Diseases (14 Classes)

| # | Disease | Scientific Name | Treatment |
|---|---------|----------------|-----------|
| 1 | Healthy | Normal | Continue regular care |
| 2 | Early Blight | Alternaria solani | Apply neem oil or copper fungicide |
| 3 | Late Blight | Phytophthora infestans | URGENT: Apply copper fungicide immediately |
| 4 | Powdery Mildew | Erysiphaceae | Improve airflow, spray neem oil |
| 5 | Downy Mildew | Peronosporaceae | Reduce humidity, apply copper fungicide |
| 6 | Leaf Spot (Fungal) | Various fungi | Remove infected leaves, apply fungicide |
| 7 | Bacterial Spot | Xanthomonas | Apply copper bactericide |
| 8 | Rust Disease | Pucciniales | Apply sulfur fungicide |
| 9 | Mosaic Virus | Virus | Remove plant, control aphids |
| 10 | Leaf Curl Virus | Begomovirus | Use sticky traps for whitefly |
| 11 | Nutrient Deficiency | N/P/K lacking | Test soil pH, apply fertilizer |
| 12 | Root Rot/Wilting | Fusarium/Pythium | Improve drainage, reduce watering |
| 13 | Sooty Mold | Capnodiales | Treat aphid infestation first |
| 14 | Anthracnose | Colletotrichum | Apply copper fungicide |

---

## 🧠 Training Pipeline

The training pipeline is optimized for Kaggle Notebooks to take advantage of their fast I/O and free dual T4 GPUs.

### The Dataset

The training data is a hybrid blend to ensure maximum real-world resilience:

1. **Standardized Base** — Filtered and remapped classes from [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
2. **Wild Data Injection** — Automated web-scraping (via `icrawler`) to inject real-world photos

### Training Steps

1. Create a new Kaggle Notebook with **GPU** accelerator
2. Upload the provided training script
3. The script will automatically:
   - Download PlantVillage dataset
   - Scrape missing real-world images
   - Merge, balance, and augment the data
   - Execute multi-phase transfer learning
4. Save final weights as `best_model.keras`

---

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `best_model.keras` | Path to trained model |
| `IMAGE_SIZE` | `260x260` | Model input dimension |
| `PORT` | `5000` | Server port |

---

## 🛠️ Troubleshooting

### "Model not found" Error

```
Failed to load model: best_model.keras
```

**Fix:** Ensure `best_model.keras` exists in the project root directory.

---

### "Invalid image data" Error

**Fix:** Ensure the image is valid (not corrupted) and properly base64 encoded.

---

### Out of Memory

The model requires ~4GB RAM. Close other applications or reduce concurrent requests.

---

### CORS Issues

CORS is enabled for all origins by default. If you need stricter security, modify the `after_request` function in `app.py`.

---

## 📦 Requirements

```
flask>=2.0.0
tensorflow>=2.10.0
opencv-python>=4.5.0
numpy>=1.21.0
matplotlib>=3.5.0
```

---

## 🚀 Running the Server

### Method 1: Direct Python

```bash
python app.py
```

### Method 2: Custom Port

```bash
set PORT=8080    # Windows
python app.py
```

### Method 3: Production (Gunicorn)

```bash
pip install gunicorn
gunicorn -w 1 -b 0.0.0.0:5000 app:app
```

---

## 🛤️ Roadmap

- [ ] Test-Time Augmentation (TTA) for higher confidence scoring
- [ ] Export to `.tflite` for edge/mobile deployment
- [ ] FastAPI backend for production web integration

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Credits

- **Model Architecture:** EfficientNetB2 (Google Research)
- **Framework:** TensorFlow & Keras
- **API:** Flask
- **Dataset:** PlantVillage + Real-world scraping
- **Developer:** Gaurav Mahajan
