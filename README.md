# 🌸 FlowerVision
### Deep Learning-Based Flower Classification Using MobileNetV2 and SVM

FlowerVision is a Computer Vision project that classifies flower images into five categories using deep feature extraction with **MobileNetV2** and a **Support Vector Machine (SVM)** classifier.

The project combines transfer learning, deep feature extraction, classical machine learning, and a desktop graphical interface. Once the required packages and model files are installed locally, image prediction works **offline**.

## Project Team | فريق المشروع

- أحمد إيهاب رفعت عثمان
- منة محمد محمد دياب
- ياسمين مصطفى يسن
- ملك طارق صالح البلاسي

## Supported Flower Classes

- Daisy
- Dandelion
- Roses
- Sunflowers
- Tulips

## Model Architecture

**Final model:** MobileNetV2 + Average/Max Pooling + RBF SVM

1. Input image
2. Image preprocessing using the MobileNetV2 ImageNet transform
3. Pretrained MobileNetV2 feature extractor
4. Global Average Pooling (1,280 features)
5. Global Max Pooling (1,280 features)
6. Concatenation into a 2,560-dimensional feature vector
7. StandardScaler
8. RBF-kernel Support Vector Machine

| Component | Configuration |
|---|---|
| Backbone | MobileNetV2 pretrained on ImageNet |
| Pooling | Global Average + Global Max |
| Feature dimensions | 2,560 |
| Scaling | StandardScaler |
| Classifier | SVM |
| Kernel | RBF |
| C | 10 |
| Gamma | scale |
| Classes | 5 |

## Dataset

The project uses the public `flower_photos` dataset.

| Split | Images |
|---|---:|
| Training | 2,348 |
| Validation | 588 |
| Held-out Test | 734 |
| **Total** | **3,670** |

The dataset images are **not stored in this GitHub repository**. This keeps the repository smaller and avoids uploading thousands of image files.

- **For inference:** the dataset is not required. The saved SVM model and MobileNetV2 weights are included in the repository.
- **For retraining/reproducing the experiments:** download and prepare the dataset by running `python src/prepare_dataset.py`. This step requires an internet connection.

The dataset is split using stratified sampling. The held-out Test split was excluded from model selection and training.

## Model Performance

### 5-Fold Cross-Validation

Model selection was performed on the combined Training + Validation development set using Stratified 5-Fold Cross-Validation.

| Metric | Result |
|---|---:|
| Mean CV Accuracy | 90.74% |
| Mean CV Macro F1 | 90.60% |
| Pooled OOF Macro F1 | 90.61% |

### Final Held-Out Test Results

The selected model was evaluated on the untouched held-out Test split after model selection.

| Metric | Result |
|---|---:|
| Test Accuracy | **91.69%** |
| Macro Precision | 91.58% |
| Macro Recall | 91.70% |
| Macro F1-Score | **91.58%** |
| Weighted F1-Score | 91.71% |

### Per-Class Test Performance

| Flower Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Daisy | 92.74% | 90.55% | 91.63% | 127 |
| Dandelion | 94.35% | 93.30% | 93.82% | 179 |
| Roses | 85.11% | 93.75% | 89.22% | 128 |
| Sunflowers | 93.48% | 92.14% | 92.81% | 140 |
| Tulips | 92.21% | 88.75% | 90.45% | 160 |

These are the recorded results from the project's final held-out test evaluation. Do not use this Test split to tune hyperparameters or select another model.

## Quick Start: Run the Desktop Application

### 1. Download the project

```bash
git clone https://github.com/Eng-ahmedosman/FlowerVision.git
cd FlowerVision
```

Alternatively, use **Code → Download ZIP** on GitHub and extract the archive.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the project dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Install PyTorch and TorchVision for your device

PyTorch installation differs depending on the operating system and whether you want CPU or GPU execution. Use the official PyTorch installation selector and choose the options that match your computer:

https://pytorch.org/get-started/locally/

Install the generated command in the activated virtual environment. Install a matching PyTorch and TorchVision build.

### 5. Launch FlowerVision

```bash
python src/flower_app_mobilenet.py
```

Choose a flower image in the application to view the predicted class.

## Running in Google Colab

A ready-to-use inference notebook is included in the **FlowerVision Team Package**:

`notebooks/FlowerVision_Colab_Inference.ipynb`

1. Open Google Colab.
2. Upload/open the notebook from the Team Package.
3. Follow the notebook cells in order.
4. Upload a flower image when prompted.
5. Run inference using the saved model.

Colab normally provides PyTorch already. If the notebook reports a missing dependency, follow the installation cell in the notebook. Select a GPU runtime if you want GPU acceleration; CPU inference is also supported.

## Testing with Images Outside the Dataset

The **FlowerVision Team Package** includes five sample flower images intended for practical inference testing. These are separate from the training dataset and can be used to check the application without downloading `flower_photos`.

For a fair practical check, also test with your own flower photographs that were not used during training.

## Reproducing the Training Pipeline

The following steps are for users who want to reproduce the experiments. They are **not required** to run the desktop application.

1. Prepare and split the dataset:

   ```bash
   python src/prepare_dataset.py
   ```

2. Extract traditional image features:

   ```bash
   python src/extract_features.py
   ```

3. Extract MobileNetV2 deep features:

   ```bash
   python src/extract_mobilenet_features.py
   ```

4. Run model selection with 5-fold cross-validation:

   ```bash
   python src/evaluate_mobilenet_cv.py
   ```

5. Run the final held-out Test evaluation only after model selection is complete:

   ```bash
   python src/evaluate_mobilenet_final_test.py
   ```

**Important:** the cross-validation stage evaluates multiple configurations and can take a long time, especially on CPU. The final Test split must remain separate from model selection. Do not tune the model based on final Test results.

## Repository Contents

- `src/` — data preparation, feature extraction, evaluation, and application scripts.
- `models/deep_learning/cross_validation/` — selected MobileNetV2 + SVM model and cross-validation outputs.
- `models/deep_learning/final_test/` — final held-out test metrics and reports.
- `models/pretrained/` — local pretrained MobileNetV2 weights.
- `data/processed/` — dataset manifest and descriptive metadata; not the original flower images.
- `requirements.txt` — common Python dependencies.
- `notebooks/` — the Colab inference notebook is supplied in the separate Team Package.

## Offline Inference

After Python dependencies, PyTorch/TorchVision, the saved SVM model, and the pretrained MobileNetV2 weights are present locally, the desktop application can classify images without an internet connection.

Internet is required for initial package installation and for downloading the dataset if you want to reproduce training.

## Technologies

Python · PyTorch · TorchVision · MobileNetV2 · OpenCV · NumPy · Pandas · Scikit-learn · Matplotlib · Tkinter

---

**FlowerVision | Computer Vision Project**
