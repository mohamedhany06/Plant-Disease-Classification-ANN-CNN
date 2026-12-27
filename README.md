# Plant Disease Classification Using ANN and CNN

A deep learning project comparing **Artificial Neural Networks (ANN)**, a **Baseline CNN**, and an **Improved CNN** for automated plant leaf disease classification using the **PlantVillage dataset** (Kaggle: `emmarex/plantdisease`).

## Overview
- **Dataset:** PlantVillage (multi-class leaf disease image dataset).
- **Pipeline Optimization:** Optimized data loading with `tf.data` (`prefetch`) and tuned batch sizing to prevent RAM bottlenecks in Google Colab.
- **Models Compared:**
  1. Artificial Neural Network (ANN)
  2. Baseline Convolutional Neural Network (CNN)
  3. Improved CNN (tuned learning rate, dropout regularization, and early stopping)

## Techniques & Tools
- **Frameworks:** TensorFlow / Keras, NumPy, Scikit-learn, Matplotlib
- **Regularization & Tuning:** Dropout (0.5), Learning Rate tuning (`0.0001` / `0.0005`), Early Stopping (patience = 5)
- **Evaluation:** Classification reports (cleaned class names), confusion matrices, and accuracy/loss curves.

## How to Run
1. Download the dataset from [Kaggle - PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease).
2. Open `plant_disease_classification.ipynb` in Jupyter Notebook or Google Colab.
3. Update the dataset path and run the cells sequentially.
