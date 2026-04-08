import pandas as pd
import numpy as np
import os
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import f1_score, accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

def feature_engineering(df):
    df_eng = df.copy()
    df_eng['GPR'] = (0.7 * df_eng['Curricular units 2nd sem (grade)'] + 0.3 * df_eng['Curricular units 1st sem (grade)'])
    df_eng['AM'] = df_eng['Curricular units 2nd sem (approved)'] - df_eng['Curricular units 1st sem (approved)']
    df_eng['CER'] = df_eng['Curricular units 2nd sem (approved)'] / (df_eng['Curricular units 2nd sem (enrolled)'] + 1e-5)
    df_eng['Tuition_Impact'] = df_eng['Tuition fees up to date'] * df_eng['Curricular units 2nd sem (grade)']
    drops = [col for col in df_eng.columns if 'International' in col or 'Father' in col]
    return df_eng.drop(columns=drops)

def main():
    df = pd.read_csv('data.csv', sep=';')
    le = LabelEncoder()
    y = le.fit_transform(df['Target'])
    X = df.drop(columns=['Target'])
    enrolled_idx = list(le.classes_).index('Enrolled')

    X_train_f, X_test, y_train_f, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train_f, y_train_f, test_size=0.1765, random_state=42, stratify=y_train_f)

    print("Benchmarking Classical ML Models (on Raw Data):")
    models = {
        "Naive Bayes": GaussianNB(),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": xgb.XGBClassifier(random_state=42)
    }
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    for name, clf in models.items():
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)
        macro = f1_score(y_test, y_pred, average='macro')
        enrolled = f1_score(y_test, y_pred, labels=[enrolled_idx], average=None)[0]
        print(f"{name:15} | Macro F1: {macro:.4f} | Enrolled F1: {enrolled:.4f}")

    print("\nEvaluating Proposed Robust Pipeline components:")
    # Baseline XGBoost
    base_clf = xgb.XGBClassifier(random_state=42)
    base_clf.fit(X_train_s, y_train)
    y_pred_base = base_clf.predict(X_test_s)
    print(f"Strict Baseline (XGB)  | Macro F1: {f1_score(y_test, y_pred_base, average='macro'):.4f} | Enrolled F1: {f1_score(y_test, y_pred_base, labels=[enrolled_idx], average=None)[0]:.4f}")

    # Features + SMOTEENN
    X_train_e = feature_engineering(X_train)
    X_test_e = feature_engineering(X_test)
    scaler_e = StandardScaler()
    X_train_es = scaler_e.fit_transform(X_train_e)
    X_test_es = scaler_e.transform(X_test_e)
    
    pipe = ImbPipeline([('s', SMOTEENN(random_state=42)), ('c', xgb.XGBClassifier(random_state=42))])
    pipe.fit(X_train_es, y_train)
    y_pred_pipe = pipe.predict(X_test_es)
    print(f"Features + SMOTEENN    | Macro F1: {f1_score(y_test, y_pred_pipe, average='macro'):.4f} | Enrolled F1: {f1_score(y_test, y_pred_pipe, labels=[enrolled_idx], average=None)[0]:.4f}")

    # Final Pipeline (with threshold 0.35)
    probs = pipe.predict_proba(X_test_es)
    y_final = []
    tau = 0.35
    for p in probs:
        if p[enrolled_idx] > tau: y_final.append(enrolled_idx)
        else:
            others = [i for i in range(len(p)) if i != enrolled_idx]
            y_final.append(others[np.argmax(p[others])])
    print(f"Full Robust Pipeline   | Macro F1: {f1_score(y_test, y_final, average='macro'):.4f} | Enrolled F1: {f1_score(y_test, y_final, labels=[enrolled_idx], average=None)[0]:.4f}")

if __name__ == "__main__":
    main()
