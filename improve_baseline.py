import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import os
import warnings

warnings.filterwarnings('ignore')

def load_dataset():
    if os.path.exists('data.csv'):
        return pd.read_csv('data.csv', sep=';')
    else:
        raise FileNotFoundError("Could not find data.csv")

def feature_engineering(df):
    """
    Apply row-wise feature engineering based on literature recommendations.
    Captures academic progression and financial-academic interactions.
    """
    df_eng = df.copy()
    
    # 1. Academic Progression Trends
    # Difference in grades between 2nd and 1st semester
    df_eng['Grade_Trend'] = df_eng['Curricular units 2nd sem (grade)'] - df_eng['Curricular units 1st sem (grade)']
    
    # Difference in approved units
    df_eng['Approval_Trend'] = df_eng['Curricular units 2nd sem (approved)'] - df_eng['Curricular units 1st sem (approved)']
    
    # Ratio of approved to enrolled in 2nd semester (to capture current semester success rate)
    # Add small epsilon to avoid division by zero
    df_eng['Pass_Rate_2nd_Sem'] = df_eng['Curricular units 2nd sem (approved)'] / (df_eng['Curricular units 2nd sem (enrolled)'] + 0.001)
    
    # 2. Financial-Academic Integration interaction
    # (Tuition up to date is binary 0/1)
    df_eng['Tuition_x_Performance'] = df_eng['Tuition fees up to date'] * df_eng['Curricular units 2nd sem (approved)']

    # 3. Multicollinearity drops (we drop after deriving trends to keep the information but remove collinearity)
    features_to_drop = []
    for col in df_eng.columns:
        if 'International' in col or 'Father\'s occupation' in col or 'Fathers occupation' in col or '1st sem (approved)' in col:
            features_to_drop.append(col)
            
    df_eng = df_eng.drop(columns=features_to_drop)
    
    return df_eng

def main():
    print("Loading dataset and applying novel feature engineering...")
    df_raw = load_dataset()
    
    target_col = 'Target' if 'Target' in df_raw.columns else df_raw.columns[-1]
    
    # Separate features and target early so target isn't engineered
    X = df_raw.drop(columns=[target_col])
    y = df_raw[target_col]
    
    # Apply Feature Engineering
    X_eng = feature_engineering(X)
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 80/20 Stratified Split - PREVENTS LEAKAGE
    X_train, X_test, y_train, y_test = train_test_split(
        X_eng, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nFeature count increased/modified to: {X_eng.shape[1]}")
    print("\nTraining and Evaluating Models with Hybrid SMOTEENN and Cost-Sensitive weights...")
    print("Targeting 'Enrolled' F1-Score of 0.60 - 0.65 as our realistic, leak-free ceiling.\n")
    
    # Define models with algorithmic cost-sensitive features enabled
    models = {
        "Random Forest (Balanced)": RandomForestClassifier(
            random_state=42, n_jobs=-1, class_weight='balanced'
        ),
        "LightGBM (Balanced)": lgb.LGBMClassifier(
            random_state=42, n_jobs=-1, verbose=-1, class_weight='balanced'
        ),
        "CatBoost (Balanced)": CatBoostClassifier(
            random_state=42, verbose=0, thread_count=-1, auto_class_weights='Balanced'
        )
    }
    
    # We will use SMOTEENN (Hybrid Resampling per literature)
    resampler = SMOTEENN(random_state=42)
    
    for name, clf in models.items():
        # Pipeline ensures leakage-free cross-validation/training
        model = ImbPipeline([
            ('resampler', resampler),
            ('classifier', clf)
        ])
        
        # Fit strictly on train
        model.fit(X_train_scaled, y_train)
        
        # Predict strictly on test
        y_pred = model.predict(X_test_scaled)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        
        print(f"{'='*50}")
        print(f"Model: {name}")
        print(f"Macro F1:  {macro_f1:.4f}")
        for index, class_name in enumerate(le.classes_):
            cls_f1 = f1_score(y_test, y_pred, labels=[index], average=None)[0]
            print(f" - {class_name} F1: {cls_f1:.4f}")

if __name__ == "__main__":
    main()
