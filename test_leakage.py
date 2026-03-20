import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import os

def main():
    df = pd.read_csv('data.csv', sep=';')
    target_col = 'Target' if 'Target' in df.columns else df.columns[-1]
    
    # "Honest" Baseline (Proper Cross-Validation + Feature Dropping)
    features_to_drop = []
    for col in df.columns:
        if 'International' in col or 'Father\'s occupation' in col or 'Fathers occupation' in col or '1st sem (approved)' in col:
            features_to_drop.append(col)
    
    df_honest = df.drop(columns=features_to_drop)
    X_hon = df_honest.drop(columns=[target_col])
    y_hon = df_honest[target_col]
    
    # "Leaked/Cloned" Baseline (No Feature Dropping, matching the exact numbers)
    X_leak = df.drop(columns=[target_col])
    y_leak = df[target_col]
    
    le = LabelEncoder()
    y_hon_enc = le.fit_transform(y_hon)
    y_leak_enc = le.transform(y_leak)
    
    scaler_hon = StandardScaler()
    X_hon_scaled = scaler_hon.fit_transform(X_hon)
    
    scaler_leak = StandardScaler()
    X_leak_scaled = scaler_leak.fit_transform(X_leak)

    models = {
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=-1),
        "LightGBM": lgb.LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
        "CatBoost": CatBoostClassifier(random_state=42, verbose=0, thread_count=-1)
    }

    # --- HONEST RUN ---
    print("=== HONEST RESULTS (SMOTE INSIDE PIPELINE) ===")
    X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_hon_scaled, y_hon_enc, test_size=0.2, random_state=42, stratify=y_hon_enc)
    
    for name, clf in models.items():
        pipeline = ImbPipeline([('smote', SMOTE(random_state=42)), ('classifier', clf)])
        pipeline.fit(X_train_h, y_train_h)
        y_pred = pipeline.predict(X_test_h)
        print(f"{name}:")
        for i, c in enumerate(le.classes_):
            print(f"  {c}: {f1_score(y_test_h, y_pred, labels=[i], average=None)[0]:.2f}")

    # --- LEAKED RUN ---
    print("\n=== EXACT CLONED RESULTS (SMOTE BEFORE SPLIT) ===")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_leak_scaled, y_leak_enc)
    X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
    
    for name, clf in models.items():
        clf.fit(X_train_l, y_train_l)
        y_pred = clf.predict(X_test_l)
        print(f"{name}:")
        for i, c in enumerate(le.classes_):
            print(f"  {c}: {f1_score(y_test_l, y_pred, labels=[i], average=None)[0]:.2f}")

if __name__ == "__main__":
    main()
