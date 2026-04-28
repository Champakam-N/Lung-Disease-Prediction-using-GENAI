# Multimodal Lung Disease Detection using Deep Learning and Generative AI

## Overview
This project is a multimodal lung disease detection system that combines:

- Chest X-ray image analysis using ResNet50
- Clinical text feature extraction using BART
- Feature fusion for disease classification
- Flask web application for user interaction

The system predicts the following diseases:

1. COVID-19
2. Normal
3. Pneumonia
4. Tuberculosis

---

## Features
- User Registration and Login Authentication
- X-ray Image Upload
- Clinical Data Input:
  - Age
  - Fever
  - Cough
  - Oxygen Level

- Multimodal Feature Fusion:
  - Image Features (ResNet50)
  - Clinical Text Features (BART)

- Disease Prediction
- Confidence Score Visualization
- Pie Chart Prediction Distribution
- Confusion Matrix Evaluation
- Classification Report

---

## Technologies Used

### Frontend
- HTML
- CSS
- Bootstrap

### Backend
- Flask
- Python

### Deep Learning
- TensorFlow / Keras
- ResNet50
- BART (Transformers)
- PyTorch

### Libraries
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

### Database
- SQLite

---

## Project Structure

```bash
project/
│
├── app.py
├── train.py
├── test.py
├── requirements.txt
│
├── static/
│   └── uploads/
│
└── templates/
    ├── index.html
    ├── login.html
    ├── register.html
    ├── about.html
    └── predict.html
```

---

## Dataset
Dataset contains:

- Chest X-ray images
- Clinical patient data
- Labels:
  - COVID19
  - NORMAL
  - PNEUMONIA
  - TUBERCULOSIS

Train/Test split performed using:

```python
train_df = df[df['image_path'].str.contains("train")]
test_df = df[df['image_path'].str.contains("test")]
```

---

## Model Architecture

### Image Feature Extraction
- ResNet50 (Pretrained)

### Text Feature Extraction
- Facebook BART Base

### Fusion Model
Concatenation of:
- Image embeddings
- Clinical text embeddings

Classifier:

- Dense(256, ReLU)
- Dense(128, ReLU)
- Dense(4, Softmax)

---

## Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/lung-disease-detection.git
cd lung-disease-detection
```

### Create Virtual Environment

```bash
python -m venv venv
```

Activate:

Windows
```bash
venv\Scripts\activate
```

Linux/Mac
```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Training

Run:

```bash
python train.py
```

Generates:

- Trained model:
```bash
lung_multimodal_model.h5
```

---

## Run Flask Application

```bash
python app.py
```

Open:

```bash
http://127.0.0.1:5000/
```

---

## Output
System displays:

- Predicted disease
- Confidence percentage
- Probability distribution pie chart

---

## Performance Evaluation

Includes:

- Accuracy Graph
- Confusion Matrix
- Classification Report

---

## Future Enhancements
- Explainable AI (XAI)
- Attention-based multimodal fusion
- Deployment on cloud
- Real-time hospital integration

---

## Authors
Developed for academic research and disease prediction using multimodal deep learning.
