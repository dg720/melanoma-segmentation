# Melanoma Segmentation

Accurately segment melanoma lesions in dermoscopic imagery using a U-Net-based deep learning workflow.

## Overview
This project prepares the ISIC 2018 dermoscopy dataset, trains a convolutional neural network, and produces predicted lesion masks. It is designed for computer vision practitioners evaluating classic medical image segmentation techniques.

## Architecture
Data ingestion and augmentation are handled with OpenCV and imgaug before saving NumPy arrays for repeatable experiments. A TensorFlow/Keras U-Net model is trained with callback-driven optimisation, and a lightweight inference script thresholds the predicted probability maps into binary masks for visual inspection.

## Key techniques & patterns
- U-Net style encoder–decoder with skip connections for dense pixel-wise prediction.
- Extensive augmentation (flips and rotations) to diversify a limited clinical dataset.
- Keras callbacks (model checkpointing, learning-rate scheduling, early stopping) to stabilise training.
- OpenCV-based preprocessing and post-processing to resize imagery and align predictions with ground truth.

## Limitations & future work
- File paths and hyperparameters are hard coded, limiting portability and reproducibility across environments.
- Training and inference scripts operate imperatively, making parameter sweeps and experimentation cumbersome.
- Evaluation metrics beyond accuracy are absent; adding Dice or Jaccard scores would improve medical relevance.
- Model storage uses legacy `.keras` checkpoints and NumPy dumps; introducing a configuration-driven pipeline would modernise the workflow.

## Project structure
```
melanoma-segmentation/
├── data/                    # Raw, interim, processed, and external datasets
├── models/                  # Persisted checkpoints and derived artefacts
├── notebooks/               # Exploratory experimentation notebooks
├── reports/                 # Generated figures and analysis outputs
├── src/                     # Python package with training and inference code
│   ├── dataset.py           # Dataset preparation and augmentation script
│   ├── modeling/            # Model definition, training loop, and prediction helper
│   ├── plots.py             # Placeholder for future visualisation utilities
│   └── services/            # Placeholder for external integrations
└── requirements.txt         # Python dependencies for the pipeline
```
