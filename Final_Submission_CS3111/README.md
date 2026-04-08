# Student Dropout Prediction: Robust Pipeline & Reproducibility Package

This repository contains the source code and research paper for the CS3111 Individual Research Task on Student Dropout Prediction.

## Project Overview
The project addresses the challenge of predicting the "Enrolled" minority class in the UCI Student Dropout dataset. It exposes the risk of "Information Contamination" (data leakage) from improper resampling and proposes a robust pipeline utilizing:
- **Advanced Feature Engineering**: Grade Progression Ratio (GPR) and Academic Momentum (AM).
- **Hybrid Resampling**: SMOTEENN applied strictly to training folds.
- **Probability Threshold Moving**: Optimizing the decision boundary for the minority class.

## Contents
- `main.pdf`: The 8-page IEEE-style research paper.
- `reproduce_results.py`: The primary script to reproduce the robust pipeline results and generate the confusion matrix.
- `benchmark_all.py`: A benchmarking script comparing Naive Bayes, KNN, SVM, RF, and XGBoost on raw data.
- `data.csv`: The UCI Student Dropout dataset.
- `requirements.txt`: Python dependencies.
- `robust_confusion_matrix.png`: Visual output of the final model.

## How to Reproduce Results
1. Ensure you have Python 3.10+ installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the reproduction script:
   ```bash
   python reproduce_results.py
   ```
4. To see the full benchmarking of classical ML models:
   ```bash
   python benchmark_all.py
   ```

## Dataset Reference
Realinho, V., Machado, J., Baptista, L., & Martins, R. V. (2022). Predicting student dropout and academic success. *Data*, 13(11). [UCI Repository Link](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
