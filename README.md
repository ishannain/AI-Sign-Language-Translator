# AI Sign Language Translator

A real-time system that captures hand gestures via webcam (using MediaPipe + OpenCV),
recognizes sign-language gestures using a **self-trained machine learning model**,
and translates them into text (and optionally speech).

> ⚠️ This project trains its **own** model from scratch on collected gesture data.
> No pretrained sign-language model is used — data collection, preprocessing,
> training, and evaluation are all part of this pipeline.

---

## 📁 Project Structure

```
AI Sign Language Translator/
├── dataset/                # All gesture data
│   ├── raw/                 # Original captured images/landmark data, per-class
│   └── processed/           # Cleaned/normalized data ready for training (e.g. CSV of landmarks)
│
├── src/                     # Core source code (importable Python package)
│   ├── data/                 # Scripts for data collection & preprocessing
│   ├── training/              # Model training & evaluation scripts
│   ├── inference/              # Real-time webcam prediction / translation logic
│   └── models/                 # Model architecture definitions (custom classes)
│
├── trained_models/          # Saved trained model files (.pkl, .h5, .pt, etc.)
├── utils/                   # Shared helper functions (drawing, config, logging, etc.)
├── notebooks/                # Jupyter notebooks for experimentation & EDA
├── outputs/                 # Generated results
│   ├── predictions/           # Saved prediction logs / translated text
│   ├── logs/                   # Training logs, metrics
│   └── visualizations/          # Confusion matrices, accuracy/loss plots, etc.
│
├── docs/                     # Documentation (design notes, architecture diagrams, reports)
├── assets/                   # Static, non-code files
│   ├── images/                 # Screenshots, sample frames
│   ├── gifs/                    # Demo GIFs for README/portfolio
│   └── icons/                   # UI icons (if a GUI/app is built later)
│
├── main.py                   # Single entry point to run the application
├── requirements.txt           # Python dependencies
├── .gitignore                  # Files/folders excluded from git
└── README.md                    # This file
```

## 🎯 Project Goals
1. Collect hand-gesture data using webcam + MediaPipe hand landmarks.
2. Preprocess landmark data into a clean, structured dataset.
3. Train a custom classification model to recognize signs.
4. Run real-time inference to translate signs into text.
5. (Stretch) Convert translated text into speech.

## 🚀 Getting Started
```bash
# 1. Activate your virtual environment (already done)
# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app (to be implemented in later steps)
python main.py
```

## 🛠️ Tech Stack
- **OpenCV** — webcam capture & image processing
- **MediaPipe** — hand landmark detection
- **NumPy / Pandas** — data handling
- **Matplotlib** — visualization
- **(Planned)** scikit-learn / TensorFlow / PyTorch — model training

## 📌 Status
- [x] Project structure created
- [ ] Data collection script
- [ ] Preprocessing pipeline
- [ ] Model training
- [ ] Real-time inference
- [ ] UI / final integration

---
*Next steps will be added incrementally — this README will be updated as the project grows.*
