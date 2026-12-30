# Insect Identification using Deep Learning (Transfer Learning)

A Computer Vision project built with TensorFlow and Keras to classify and identify insect species from images using MobileNetV2.

## Features
- **Transfer Learning** with pre-trained `MobileNetV2` for fast convergence and high accuracy.
- **Data Augmentation** (rotation, shifting, flipping) to improve generalization on field images.
- **CLI Prediction Script** to easily test new images.

## Setup & Installation
1. Clone the repository:
   ```bash
   git clone https://github.com
   cd insect-identification
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Add your dataset inside `dataset/train/` and `dataset/val/` organized by class folders.

## Usage
**Train the model:**
```bash
python train.py
```

**Predict on a new image:**
```bash
python predict.py sample_insect.jpg
```
