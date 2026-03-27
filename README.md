# 🌿 Plant Disease & Symptom Detector 

An advanced, deployment-ready image classification pipeline built with TensorFlow and Keras. This project uses a fine-tuned **EfficientNetB2** model to identify 14 different health conditions and diseases, with a specialized focus on real-world accuracy for medicinal, Ayurvedic, and agricultural plants.

## 🚀 Overview

Many open-source plant disease models train exclusively on lab-condition datasets (like PlantVillage) and fail when tested on messy, real-world photos. This repository solves the "Domain Gap" by combining standardized datasets with heavily augmented, scraped real-world imagery. 

The model acts as a highly accurate diagnostic engine, providing not just the disease name, but the confidence level and actionable treatment advice.

### ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Two-Stage Transfer Learning** | Frozen EfficientNetB2 base for head training, followed by microscopic learning rate (`1e-5`) fine-tuning of top 40-100 layers |
| **Mixed Precision Training** | Optimized for Kaggle P100/T4 GPUs using `mixed_float16` — cuts training time in half, doubles batch capacity |
| **Heavy Augmentation** | Simulates bad camera angles, harsh sunlight, and deep shadows using `tf.image` operations |
| **Resilient Data Pipeline** | `tf.data.Dataset` with `.cache()` and `.prefetch(AUTOTUNE)` alongside bulletproof OpenCV image loaders |

## 📊 The Dataset

The training data is a hybrid blend to ensure maximum real-world resilience:

1. **Standardized Base** — Filtered and remapped classes from the [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
2. **Wild Data Injection** — Automated web-scraping (via `icrawler`) to inject real-world photos of Ayurvedic and medicinal plants

### Supported Classes (14)

```
healthy, early_blight, late_blight, powdery_mildew, downy_mildew, 
leaf_spot_fungal, bacterial_spot, rust_disease, mosaic_virus, 
leaf_curl_virus, nutrient_deficiency, root_rot_wilting, sooty_mold, anthracnose
```

## 💻 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Web Interface

```bash
python app.py
```

Then open [http://localhost:5000](http://localhost:5000) in your browser — drag and drop any plant leaf image to get instant disease diagnosis with treatment recommendations.

### 3. Run Local CLI Inference

```bash
python test_local.py
```

The script will prompt you for an image path and output the predicted disease with treatment advice.

## 🏗️ Project Structure

```
├── app.py              # Flask backend API
├── index.html          # Web UI (drag-and-drop)
├── best_model.keras    # Trained EfficientNetB2 model
├── class_names.txt     # 14 disease class labels
├── requirements.txt    # Python dependencies
├── test_local.py       # Local CLI testing script
└── README.md           # This file
```

## 🧠 Training the Model (Kaggle)

The training pipeline is optimized for Kaggle Notebooks to take advantage of their fast I/O and free dual T4 GPUs.

1. Create a new Kaggle Notebook with **GPU** accelerator
2. Upload the provided training script
3. The script will automatically:
   - Download PlantVillage dataset
   - Scrape missing real-world images
   - Merge, balance, and augment the data
   - Execute multi-phase training
4. Save final weights as `best_model.keras`

## 🛠️ Roadmap

- [ ] Implement Test-Time Augmentation (TTA) for higher confidence scoring
- [ ] Export to `.tflite` for edge deployment on mobile devices
- [ ] FastAPI backend for production web integration

## 📄 License

MIT License — free to use, modify, and distribute.
