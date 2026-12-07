# 🌸 FlowerVision
### Deep Learning-Based Flower Classification Using MobileNetV2 and SVM

FlowerVision is a Computer Vision project designed to classify flower images into five categories using deep feature extraction with **MobileNetV2** and a **Support Vector Machine (SVM)** classifier.

The project combines transfer learning, feature engineering, machine learning, and a desktop graphical user interface to deliver an offline flower classification system.

---

## 🚀 Project Overview

FlowerVision recognizes five flower categories:

- Daisy
- Dandelion
- Roses
- Sunflowers
- Tulips

The final architecture uses a pretrained MobileNetV2 backbone to extract deep visual features, followed by Average and Max Pooling to generate a 2560-dimensional feature representation.

A StandardScaler and RBF-kernel SVM classifier are then used for classification.

---

## 🧠 Model Architecture

**Final Model: MobileNetV2 + AVG/MAX Pooling + RBF SVM**

Pipeline:

1. Input Image
2. Image Preprocessing
3. Pretrained MobileNetV2 Feature Extractor
4. Global Average Pooling
5. Global Max Pooling
6. Feature Concatenation (2560 Features)
7. StandardScaler
8. RBF Support Vector Machine
9. Predicted Flower Class

### Model Configuration

| Component | Configuration |
|---|---|
| Backbone | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Feature Extraction | Deep Features |
| Pooling | Average + Max |
| Feature Dimensions | 2560 |
| Feature Scaling | StandardScaler |
| Classifier | SVM |
| Kernel | RBF |
| C | 10 |
| Gamma | Scale |
| Number of Classes | 5 |

---

## 📊 Dataset

The project uses the public `flower_photos` dataset.

| Dataset Split | Images |
|---|---:|
| Training | 2,348 |
| Validation | 588 |
| Testing | 734 |
| **Total** | **3,670** |

The dataset is divided using stratified splitting to maintain class distribution.

The held-out test set is excluded from model selection and training.

---

## 📈 Model Performance

### 5-Fold Cross Validation

Model selection was performed using Stratified 5-Fold Cross Validation on the development dataset (Training + Validation).

| Metric | Result |
|---|---:|
| Mean Accuracy | 90.74% |
| Mean Macro F1 | 90.60% |
| Pooled OOF Macro F1 | 90.61% |

### Final Held-Out Test Results

The selected model was evaluated on the untouched test dataset.

| Metric | Result |
|---|---:|
| Accuracy | **91.69%** |
| Macro Precision | 91.58% |
| Macro Recall | 91.70% |
| Macro F1-Score | **91.58%** |
| Weighted F1-Score | 91.71% |

### Per-Class Performance

| Flower Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Daisy | 92.74% | 90.55% | 91.63% |
| Dandelion | 94.35% | 93.30% | 93.82% |
| Roses | 85.11% | 93.75% | 89.22% |
| Sunflowers | 93.48% | 92.14% | 92.81% |
| Tulips | 92.21% | 88.75% | 90.45% |

---

## 🖥️ Desktop Application

FlowerVision includes a graphical desktop application developed using Python Tkinter.

### Application Features

- Upload flower images.
- Display image previews.
- Classify images into five flower categories.
- Display prediction results and decision scores.
- Use GPU acceleration when CUDA is available.
- Support offline inference using locally stored model files and pretrained weights.

### Launch Application

```powershell
python src\flower_app_mobilenet.py
```

---

## 🛠️ Technologies Used

- Python
- PyTorch
- TorchVision
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Scikit-image
- Matplotlib
- Tkinter
- CUDA

---

## 📁 Project Structure

```text
FlowerVision/
│
├── data/
│   └── processed/
│       ├── class_distribution.png
│       ├── class_mapping.csv
│       ├── feature_summary.csv
│       ├── flower_dataset_manifest.csv
│       └── split_class_counts.csv
│
├── models/
│   ├── pretrained/
│   │   └── mobilenet_v2-7ebf99e0.pth
│   │
│   └── deep_learning/
│       ├── cross_validation/
│       │   ├── best_mobilenet_svm_candidate.joblib
│       │   ├── best_mobilenet_svm_metadata.json
│       │   ├── best_mobilenet_svm_oof_report.txt
│       │   └── mobilenet_svm_cv_results.csv
│       │
│       └── final_test/
│           ├── test_metrics.json
│           ├── test_classification_report.txt
│           ├── test_predictions.csv
│           └── test_confusion_matrix.png
│
├── src/
│   ├── prepare_dataset.py
│   ├── extract_features.py
│   ├── extract_mobilenet_features.py
│   ├── evaluate_mobilenet_cv.py
│   ├── evaluate_mobilenet_final_test.py
│   ├── flower_app_mobilenet.py
│   └── [Additional experiment scripts]
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone Repository

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd FlowerVision
```

### 2. Create Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Run the Application

```powershell
python src\flower_app_mobilenet.py
```

---

## 🔬 Reproducing the Training Pipeline

To reproduce the complete experimental workflow:

**Stage 1 – Dataset Preparation**

```powershell
python src\prepare_dataset.py
```

**Stage 2 – Traditional Feature Extraction**

```powershell
python src\extract_features.py
```

**Stage 3 – MobileNetV2 Deep Feature Extraction**

```powershell
python src\extract_mobilenet_features.py
```

**Stage 4 – Model Selection Using 5-Fold Cross Validation**

```powershell
python src\evaluate_mobilenet_cv.py
```

**Stage 5 – Final Held-Out Test Evaluation**

```powershell
python src\evaluate_mobilenet_final_test.py
```

**Stage 6 – Launch Desktop Application**

```powershell
python src\flower_app_mobilenet.py
```

---

## 🔒 Reproducibility and Data Integrity

- Stratified dataset splitting.
- Separate training, validation, and test sets.
- Five-fold cross-validation for model selection.
- Test data excluded from hyperparameter tuning.
- Pretrained weights stored locally.
- Final inference model stored independently.
- Offline prediction support.

---

## 🎯 Project Objective

The main objective of FlowerVision is to demonstrate how transfer learning and deep feature extraction can improve image classification performance compared with traditional handcrafted feature approaches.

The project also demonstrates the integration of deep learning and classical machine learning into a practical Computer Vision desktop application.

---

**FlowerVision | Computer Vision Project**