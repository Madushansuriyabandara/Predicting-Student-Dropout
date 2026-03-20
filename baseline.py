import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import os

def load_dataset():
    if os.path.exists('data.csv'):
        return pd.read_csv('data.csv', sep=';')
    else:
        raise FileNotFoundError("Could not find data.csv")

def main():
    df = load_dataset()
    print(f"Dataset loaded. Original Shape: {df.shape}")
    
    target_col = 'Target' if 'Target' in df.columns else df.columns[-1]
    
    features_to_drop = []
    for col in df.columns:
        if 'International' in col:
            features_to_drop.append(col)
        elif 'Father\'s occupation' in col or 'Fathers occupation' in col:
            features_to_drop.append(col)
        elif '1st sem (approved)' in col:
            features_to_drop.append(col)

    print(f"\nDropping highly correlated features to handle multicollinearity: {features_to_drop}")
    df = df.drop(columns=features_to_drop)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nTraining and Evaluating Models with SMOTE...")
    print("Benchmarking against the comparative study F1 Targets:")
    
    models = {
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=-1),
        "LightGBM": lgb.LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
        "CatBoost": CatBoostClassifier(random_state=42, verbose=0, thread_count=-1)
    }
    
    for name, clf in models.items():
        model = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', clf)
        ])
        
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        
        print(f"\n{'='*50}")
        print(f"Model: {name}")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Macro F1:  {macro_f1:.4f}")
        
        for index, class_name in enumerate(le.classes_):
            cls_f1 = f1_score(y_test, y_pred, labels=[index], average=None)[0]
            print(f" - {class_name} F1: {cls_f1:.4f}")

if __name__ == "__main__":
    main()
