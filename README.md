# Reevaluating Student Dropout Prediction: Mitigating Resampling Vulnerabilities and Proposing a Robust Pipeline

**Author:** Madushan Suriyabandara
**Repository Status:** Pre-Publication Source Code

This repository contains the codebase, empirical proofs, and pipeline architectures for our research on predicting student dropout and academic success within Higher Education Institutions (HEIs). By applying rigorous, classical Machine Learning techniques, we address critical reproducibility gaps in previously published methodologies and establish a highly robust, contamination-free pipeline.

---

## 📌 Abstract / Overview
Predicting student dropout patterns is a priority for educational data mining. We utilize the standardized UCI "Predict Students' Dropout and Academic Success" dataset. However, significant class imbalance regarding the transient 'Enrolled' minority class (18%) makes accurate predictions highly problematic.

Our research uncovers that exceptionally high baseline F1-scores ($>0.80$) frequently cited in existing literature are mathematical artifacts of **Information Contamination**—specifically caused by executing Synthetic Minority Over-sampling (SMOTE) *prior* to cross-validation splits. To resolve this, this repository formalizes a rigorous framework involving a strict `70/15/15` nested (Train/Validation/Test) split, proposing a strictly classical, robust data pipeline. 

## 🧠 Methodology & Machine Learning Concepts
The codebase strictly adheres to traditional, non-deep-learning ML concepts to establish white-box, interpretable predictions:

1. **Experimental Design & Evaluation:** We establish a rigorous evaluation bounds matrix. Instead of trusting standard cross-validation, `test_leakage.py` empirically demonstrates how pre-split boundary generation artificially inflates accuracy, allowing us to establish a new, true **Strict Baseline**.
2. **Feature Engineering:** We introduce the **Grade Progression Ratio (GPR)**, an engineered dynamic feature that measures the academic momentum between the 1st and 2nd semesters, mapping clearer probabilistic boundaries between Dropout and Graduate states.
3. **Advanced Non-Parametric Resampling:** To handle extreme class imbalance and semantic noise, we move beyond parametric methods and utilize **SMOTEENN**. This hybrid algorithm combines over-sampling with **K-Nearest Neighbors (KNN)** based Edited Nearest Neighbors (ENN) to actively delete ambiguous boundary instances.
4. **Probability Threshold Moving:** Instead of relying on rigid hyperparameter searches, we actively extract and modify the Bayes classification probability mappings. By shifting the decision threshold of the minority class to $\tau > 0.30$ on a dedicated validation set, we drastically optimize the Precision-Recall tradeoff, capturing highly at-risk students who would normally bypass traditional $0.50$ baseline thresholds.

## 📂 Repository Structure

The essential ML codebase is modularized for reproducibility and peer review:

*   `data.csv`: The official UCI dataset (ID: 697) containing student socioeconomic, macro-economic, and academic data.
*   `baseline.py`: The script reproducing the standard classification baseline using `RandomForestClassifier` and `XGBoost`.
*   `test_leakage.py`: An empirical auditing script that deliberately runs SMOTE pre-split vs. post-split to quantify "Information Contamination" metrics in previous research methodologies.
*   `improve_baseline.py`: Our **proposed pipeline**. Executes strict nested hold-out data splitting, extracts the engineered `GPR` feature, applies `SMOTEENN` safely inside the isolated training loop, and dynamically tunes the probability boundaries.
*   `Student_Dropout_Analysis.ipynb`: A Jupyter Notebook containing exploratory data analysis (EDA).
*   `generate_all_plots.py` & `generate_plots.py`: Scripts leveraging `seaborn` and `matplotlib` to programmatically render high-resolution probability density mappings and confusion matrices for the manuscript.
*   `.gitignore`: Properly restricts environments, datasets caches, and LaTeX manuscript configurations for clean source control.

## 📊 Key Findings
*   **Contamination Proof:** We empirically establish that applying SMOTE prior to data splitting artificially inflates Enrolled class F1-scores by up to 35%. 
*   **The Strict Baseline:** When tested under strict, uncontaminated 70/15/15 conditions, baseline ensemble models perform at an F1-score of roughly $\approx 0.46$.
*   **The Robust Pipeline:** Applying our feature engineering, SMOTEENN undersampling, and optimized threshold moving raises the fully validated Enrolled minority F1-score to **0.61** without utilizing deep learning.

## ⚙️ How to Run the Code

**1. Create a virtual environment and install dependencies**
Dependencies generally include `pandas`, `scikit-learn`, `imblearn`, `xgboost`, `matplotlib`, and `seaborn`.
```bash
pip install -r requirements.txt
```
*(If `requirements.txt` is not initialized, manual installation of the above classical ML libraries is required).*

**2. Verify Data Leakage Risks**
```bash
python test_leakage.py
```
*Outputs a terminal comparison matrix showing how pre-split data generates artificially high test scores compared to strict pipeline splits.*

**3. Run the Robust Pipeline**
```bash
python improve_baseline.py
```
*Executes the strictly encapsulated model structure. Outputs the ablation study metrics, threshold performance improvements, and final isolated hold-out F1-scores.*

**4. Generate Research Figures**
```bash
python generate_all_plots.py
```
*Programmatically regenerates the vector PDFs mapping confusion matrices, feature importance graphs, and probability overlaps.*