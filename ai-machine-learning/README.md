# Carcinoma Classification — ResNet18 and Custom Pooling

*Deep Learning · Computer Vision · Medical Imaging · PyTorch*

Exam project for the **Artificial Intelligence and Machine Learning** course (MSc in Data Science & Artificial Intelligence, Università degli Studi di Salerno), based on the Kaggle challenge [OX-ML Carcinoma Classification](https://www.kaggle.com/competitions/oxml-carinoma-classification).

## Problem

Classify histopathological images stained with **Hematoxylin–Eosin–Saffron (HES)** into three classes:

| Competition label | Class | Notebook label |
|---|---|---|
| -1 | Carcinoma negative (not detectable) | 0 |
| 0 | Carcinoma positive, benign | 1 |
| 1 | Carcinoma positive, malignant | 2 |

## Dataset

- **62 labelled images** (36 negative, 14 benign, 12 malignant, so the classes are imbalanced) and 124 unlabelled images for the submission
- RGB images of different sizes (about 270–900 px per side), resized to a fixed resolution
- Split: **43 train / 9 validation / 10 test**

With so little data, the main challenges are avoiding overfitting and getting a reliable evaluation.

## Approach

- **Data augmentation** with Albumentations: flips, grid distortion, blur, noise, CLAHE, coarse dropout and more, to make the most of 43 training images
- **ResNet18 implemented from scratch** in PyTorch (basic and bottleneck residual blocks)
- **Comparison of 7 global pooling functions** at the end of the network, several of them implemented by hand:
  - Max pooling
  - Learnable max–average pooling
  - Stochastic pooling
  - Weighted max pooling
  - Log-Sum-Exp (LSE) pooling
  - Generalized Mean (GeM) pooling
  - Adaptive statistical pooling (LSE + GeM + standard deviation)
- Training with AdamW (lr 1e-4) and cross-entropy loss for up to 250 epochs
- Evaluation with loss curves, metric tables and confusion matrices for each pooling variant
- **Grad-CAM** to visualise which regions of the tissue drive each prediction

## Results

*Coming soon: the notebook is being re-run so that all outputs (loss curves, tables, confusion matrices and Grad-CAM maps) are visible on GitHub.*

## Tech stack

Python, PyTorch, torchvision, torchmetrics, Albumentations, OpenCV, scikit-learn, pytorch-grad-cam, pandas, Matplotlib

## How to run

1. Download the data from the [Kaggle competition page](https://www.kaggle.com/competitions/oxml-carinoma-classification).
2. Install the dependencies: `pip install -r requirements.txt`
3. Open [`carcinoma_classification.ipynb`](carcinoma_classification.ipynb). A GPU is recommended, for example on Google Colab.

> The notebook is written in Italian.

## Disclaimer

This project was developed for academic and educational purposes only. The models are not clinically validated and must not be used for medical diagnosis or clinical decisions.
