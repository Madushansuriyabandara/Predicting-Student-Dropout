import pandas as pd
import numpy as np
import os
import json
import warnings
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data():
    for path in ['data.csv', '../data.csv']:
        if os.path.exists(path):
            return pd.read_csv(path, sep=';')
    raise FileNotFoundError("data.csv not found.")


def feature_engineering(df):
    df_eng = df.copy()
    df_eng['GPR'] = (0.7 * df_eng['Curricular units 2nd sem (grade)'] +
                     0.3 * df_eng['Curricular units 1st sem (grade)'])
    df_eng['AM'] = (df_eng['Curricular units 2nd sem (approved)'] -
                    df_eng['Curricular units 1st sem (approved)'])
    df_eng['CER'] = (df_eng['Curricular units 2nd sem (approved)'] /
                     (df_eng['Curricular units 2nd sem (enrolled)'] + 1e-5))
    df_eng['Tuition_Impact'] = (df_eng['Tuition fees up to date'] *
                                df_eng['Curricular units 2nd sem (grade)'])
    drops = [c for c in df_eng.columns if 'International' in c or 'Father' in c]
    return df_eng.drop(columns=drops)


def make_rf():
    """Return a fresh, unfitted RandomForestClassifier each call."""
    return RandomForestClassifier(
        random_state=42, n_estimators=300, max_depth=12,
        class_weight='balanced'
    )


def find_threshold(model, X_val, y_val, target_idx):
    """
    Grid-search for threshold tau that maximises Enrolled class F1 on the
    validation fold. Enrolled F1 is used as the direct proxy for minimising
    C_FN under the cost-sensitive framework (Section 4): it prioritises recall
    for the minority class while maintaining a non-degenerate precision floor,
    consistent with t* = C_FP / (C_FP + C_FN) < 0.5 when C_FN >> C_FP.
    """
    probs = model.predict_proba(X_val)
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0.05, 0.80, 76):
        preds = _apply_threshold(probs, target_idx, t)
        score = f1_score(y_val, preds, labels=[target_idx], average=None)[0]
        if score > best_f1:
            best_f1, best_t = score, t
    return round(best_t, 2)


def _apply_threshold(probs, target_idx, tau):
    """OvR threshold application: see find_threshold docstring."""
    preds = []
    n_classes = probs.shape[1]
    others = [i for i in range(n_classes) if i != target_idx]
    for p in probs:
        if p[target_idx] > tau:
            preds.append(target_idx)
        else:
            preds.append(others[int(np.argmax(p[others]))])
    return preds


def macro_f1(y_true, y_pred):
    return round(float(f1_score(y_true, y_pred, average='macro')), 4)


def enrolled_f1(y_true, y_pred, target_idx):
    scores = f1_score(y_true, y_pred, labels=[target_idx], average=None)
    return round(float(scores[0]), 4)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def exp_baseline(X_train, X_test, y_train, y_test, enrolled_idx):
    """
    Strict Baseline: Logistic Regression, no feature engineering, no resampling.
    Establishes the lower bound performance under a clean protocol.
    """
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    clf = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    clf.fit(X_tr_s, y_train)
    preds = clf.predict(X_te_s)
    return {
        'macro_f1': macro_f1(y_test, preds),
        'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx),
    }


def exp_leaky(X_full, y_full, enrolled_idx):
    """
    Deliberately LEAKY pipeline: SMOTE fitted on the FULL dataset BEFORE
    splitting, contaminating the test set distribution into synthetic training
    samples. The scaler is fitted only on the resulting training fold to isolate
    the SMOTE leakage as the sole source of contamination.
    Note: training set is larger than in clean experiments (~85% vs ~70% of
    original data) — an inherent characteristic of the leaky protocol.
    """
    X_e = feature_engineering(X_full)
    # INTENTIONAL LEAKAGE: SMOTE sees test-set instances
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_e, y_full)  # no scaling yet

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_res, y_res, test_size=0.15, random_state=42, stratify=y_res)

    # Scaler fitted on train fold only — not a source of leakage
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw)

    clf = make_rf()
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    return {
        'macro_f1': macro_f1(y_te, preds),
        'enrolled_f1': enrolled_f1(y_te, preds, enrolled_idx),
    }


def exp_no_fe(X_train, X_val, X_test, y_train, y_val, y_test, enrolled_idx):
    """Ablation: No Feature Engineering — raw features + SMOTEENN + threshold."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)

    pipe = ImbPipeline([('smoteenn', SMOTEENN(random_state=42)), ('clf', make_rf())])
    pipe.fit(X_tr_s, y_train)
    tau = find_threshold(pipe, X_va_s, y_val, enrolled_idx)
    preds = _apply_threshold(pipe.predict_proba(X_te_s), enrolled_idx, tau)
    return {
        'macro_f1': macro_f1(y_test, preds),
        'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx),
        'tau': tau,
    }


def exp_smote_only(X_tr_s, X_va_s, X_te_s, y_train, y_val, y_test, enrolled_idx):
    """Ablation: Standard SMOTE only (no ENN cleaning step) + FE + threshold."""
    pipe = ImbPipeline([('smote', SMOTE(random_state=42)), ('clf', make_rf())])
    pipe.fit(X_tr_s, y_train)
    tau = find_threshold(pipe, X_va_s, y_val, enrolled_idx)
    preds = _apply_threshold(pipe.predict_proba(X_te_s), enrolled_idx, tau)
    return {
        'macro_f1': macro_f1(y_test, preds),
        'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx),
        'tau': tau,
    }


def exp_no_resampling(X_tr_s, X_va_s, X_te_s, y_train, y_val, y_test, enrolled_idx, le=None):
    """Ablation: No resampling — FE + Random Forest + threshold moving only."""
    pipe = ImbPipeline([('clf', make_rf())])
    pipe.fit(X_tr_s, y_train)
    tau = find_threshold(pipe, X_va_s, y_val, enrolled_idx)
    preds = _apply_threshold(pipe.predict_proba(X_te_s), enrolled_idx, tau)
    res = {
        'macro_f1': macro_f1(y_test, preds),
        'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx),
        'tau': tau,
    }
    if le is not None:
        from sklearn.metrics import precision_recall_fscore_support
        p, r, f, _ = precision_recall_fscore_support(y_test, preds)
        res['class_metrics'] = {}
        for i, cls_name in enumerate(le.classes_):
            res['class_metrics'][cls_name] = {
                'precision': round(float(p[i]), 4),
                'recall': round(float(r[i]), 4),
                'f1': round(float(f[i]), 4)
            }
    return res

def exp_algorithm_benchmark(X_tr_s, X_te_s, y_train, y_test, enrolled_idx):
    """Benchmark comparing multiple classical ML algorithms on the clean separated baseline."""
    import lightgbm as lgb
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'KNN': KNeighborsClassifier(),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'SVM': SVC(random_state=42),
        'Random Forest': make_rf(),
        'XGBoost': xgb.XGBClassifier(
            random_state=42, eval_metric='mlogloss', verbosity=0,
            n_estimators=300, max_depth=6, use_label_encoder=False),
        'LightGBM': lgb.LGBMClassifier(
            random_state=42, n_estimators=300, max_depth=6,
            class_weight='balanced', verbose=-1),
    }
    
    results = {}
    for name, clf in models.items():
        clf.fit(X_tr_s, y_train)
        preds = clf.predict(X_te_s)
        results[name] = {
            'macro_f1': macro_f1(y_test, preds),
            'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx)
        }
    return results


def exp_no_resampling_no_threshold(X_tr_s, X_te_s, y_train, y_test, enrolled_idx):
    """RF + FE, no resampling, no threshold — raw predict() at default 0.5.
       Acts as the uncalibrated control against the recommended pipeline."""
    pipe = ImbPipeline([('clf', make_rf())])
    pipe.fit(X_tr_s, y_train)
    preds = pipe.predict(X_te_s)
    return {
        'macro_f1': macro_f1(y_test, preds),
        'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx),
    }

def exp_no_threshold(X_tr_s, X_te_s, y_train, y_test, enrolled_idx):
    """Ablation: FE + SMOTEENN but NO threshold moving — raw predict() at tau=0.5."""
    pipe = ImbPipeline([('smoteenn', SMOTEENN(random_state=42)), ('clf', make_rf())])
    pipe.fit(X_tr_s, y_train)
    preds = pipe.predict(X_te_s)
    return {
        'macro_f1': macro_f1(y_test, preds),
        'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx)
    }


def exp_clean_rf_smote_only(X_tr_s, X_te_s, y_train, y_test, enrolled_idx):
    """Clean Random Forest: FE + standard SMOTE (post-split) + no threshold moving.
       This acts as the strict isolation control against the leaky pipeline."""
    pipe = ImbPipeline([('smote', SMOTE(random_state=42)), ('clf', make_rf())])
    pipe.fit(X_tr_s, y_train)
    preds = pipe.predict(X_te_s)
    return {
        'macro_f1': macro_f1(y_test, preds),
        'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx)
    }


def exp_full_pipeline(X_tr_s, X_va_s, X_te_s, y_train, y_val, y_test,
                      enrolled_idx, le):
    """Full robust pipeline: FE + SMOTEENN + empirically optimised threshold."""
    pipe = ImbPipeline([('smoteenn', SMOTEENN(random_state=42)), ('clf', make_rf())])
    pipe.fit(X_tr_s, y_train)
    tau = find_threshold(pipe, X_va_s, y_val, enrolled_idx)
    preds = _apply_threshold(pipe.predict_proba(X_te_s), enrolled_idx, tau)

    # Save confusion matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f'Confusion Matrix (Robust Pipeline, tau={tau:.2f})')
    plt.tight_layout()
    plt.savefig('robust_confusion_matrix.png', dpi=150)
    plt.close()

    return {
        'macro_f1': macro_f1(y_test, preds),
        'enrolled_f1': enrolled_f1(y_test, preds, enrolled_idx),
        'tau': tau,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    df = load_data()
    le = LabelEncoder()
    y = le.fit_transform(df['Target'])
    X = df.drop(columns=['Target'])
    enrolled_idx = int(list(le.classes_).index('Enrolled'))

    # Strict 70 / 15 / 15 split
    X_train_f, X_test, y_train_f, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_f, y_train_f, test_size=0.1765, random_state=42,
        stratify=y_train_f)

    results = {}

    print("Running Experiment 1: Strict Baseline (LR) ...", flush=True)
    results['baseline'] = exp_baseline(
        X_train, X_test, y_train, y_test, enrolled_idx)
    print(f"  -> Macro F1={results['baseline']['macro_f1']}", flush=True)

    print("Running Experiment 2: Leaky Pipeline (SMOTE BEFORE split) ...", flush=True)
    results['leaky'] = exp_leaky(X, y, enrolled_idx)
    print(f"  -> Macro F1={results['leaky']['macro_f1']}", flush=True)

    print("Running Experiment 3: Ablation – No Feature Engineering ...", flush=True)
    results['ablation_no_fe'] = exp_no_fe(
        X_train, X_val, X_test, y_train, y_val, y_test, enrolled_idx)
    print(f"  -> Macro F1={results['ablation_no_fe']['macro_f1']}", flush=True)

    # Feature-engineered + scaled splits (shared by remaining ablations)
    X_tr_e = feature_engineering(X_train)
    X_va_e = feature_engineering(X_val)
    X_te_e = feature_engineering(X_test)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_e)
    X_va_s = scaler.transform(X_va_e)
    X_te_s = scaler.transform(X_te_e)

    print("Running Experiment 4: Ablation – Standard SMOTE only ...", flush=True)
    results['ablation_smote_only'] = exp_smote_only(
        X_tr_s, X_va_s, X_te_s, y_train, y_val, y_test, enrolled_idx)
    print(f"  -> Macro F1={results['ablation_smote_only']['macro_f1']}", flush=True)

    print("Running Experiment 5: Ablation – No Resampling ...", flush=True)
    results['ablation_no_resampling'] = exp_no_resampling(
        X_tr_s, X_va_s, X_te_s, y_train, y_val, y_test, enrolled_idx, le)
    print(f"  -> Macro F1={results['ablation_no_resampling']['macro_f1']}", flush=True)

    print("Running Algorithm Benchmark comparing classical ML ...", flush=True)
    results['algorithm_benchmark'] = exp_algorithm_benchmark(
        X_tr_s, X_te_s, y_train, y_test, enrolled_idx)
    for model, result in results['algorithm_benchmark'].items():
        print(f"  {model} -> Enrolled F1: {result['enrolled_f1']}", flush=True)

    print("Running Experiment 5b: Clean RF (No Resampling, No Threshold) ...", flush=True)
    results['clean_rf_no_threshold'] = exp_no_resampling_no_threshold(
        X_tr_s, X_te_s, y_train, y_test, enrolled_idx)
    print(f"  -> Macro F1={results['clean_rf_no_threshold']['macro_f1']}", flush=True)

    print("Running Experiment 6: Ablation – No Threshold Moving ...", flush=True)
    results['ablation_no_threshold'] = exp_no_threshold(
        X_tr_s, X_te_s, y_train, y_test, enrolled_idx)
    print(f"  -> Macro F1={results['ablation_no_threshold']['macro_f1']}", flush=True)

    print("Running Experiment 6.5: Clean RF (post-split SMOTE, no threshold) ...", flush=True)
    results['clean_rf_smote'] = exp_clean_rf_smote_only(
        X_tr_s, X_te_s, y_train, y_test, enrolled_idx)
    print(f"  -> Macro F1={results['clean_rf_smote']['macro_f1']}", flush=True)

    print("Running Experiment 7: Full Robust Pipeline ...", flush=True)
    results['full_pipeline'] = exp_full_pipeline(
        X_tr_s, X_va_s, X_te_s, y_train, y_val, y_test, enrolled_idx, le)
    print(f"  -> Macro F1={results['full_pipeline']['macro_f1']}", flush=True)

    # Save results to JSON
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n=== SUMMARY ===", flush=True)
    for k, v in results.items():
        print(f"  {k}: {v}", flush=True)
    print("\nResults saved to results.json", flush=True)


if __name__ == "__main__":
    main()
