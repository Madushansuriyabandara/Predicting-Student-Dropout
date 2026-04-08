"""
Multi-seed stability analysis.
Verifies that core claims hold across 5 different random seeds.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import json


def load_data():
    df = pd.read_csv('data.csv', sep=';')
    return df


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
    return RandomForestClassifier(random_state=42, n_estimators=300,
                                  max_depth=12, class_weight='balanced')


def apply_threshold(probs, target_idx, tau):
    preds = []
    n_classes = probs.shape[1]
    others = [i for i in range(n_classes) if i != target_idx]
    for p in probs:
        if p[target_idx] > tau:
            preds.append(target_idx)
        else:
            preds.append(others[int(np.argmax(p[others]))])
    return preds


def main():
    seeds = [42, 123, 456, 789, 2024]
    results = {
        'clean_rf_macro': [], 'clean_rf_enrolled': [],
        'recommended_macro': [], 'recommended_enrolled': [],
        'tau_values': [],
        'leaky_enrolled': [], 'clean_smote_enrolled': [],
        'inflation_pct': [],
    }

    df = load_data()
    le = LabelEncoder()
    y = le.fit_transform(df['Target'])
    X = df.drop(columns=['Target'])
    enrolled_idx = int(list(le.classes_).index('Enrolled'))

    for seed in seeds:
        print(f"--- Seed {seed} ---")
        X_train_f, X_test, y_train_f, y_test = train_test_split(
            X, y, test_size=0.15, random_state=seed, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_f, y_train_f, test_size=0.1765, random_state=seed,
            stratify=y_train_f)

        X_tr_e = feature_engineering(X_train)
        X_va_e = feature_engineering(X_val)
        X_te_e = feature_engineering(X_test)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_e)
        X_va_s = scaler.transform(X_va_e)
        X_te_s = scaler.transform(X_te_e)

        # 1) Clean RF (no threshold)
        pipe = ImbPipeline([('clf', make_rf())])
        pipe.fit(X_tr_s, y_train)
        preds = pipe.predict(X_te_s)
        macro = round(f1_score(y_test, preds, average='macro'), 4)
        enrolled = round(f1_score(y_test, preds, labels=[enrolled_idx],
                                   average=None)[0], 4)
        results['clean_rf_macro'].append(macro)
        results['clean_rf_enrolled'].append(enrolled)

        # 2) Recommended pipeline (threshold optimised on validation)
        probs_val = pipe.predict_proba(X_va_s)
        best_f1, best_t = 0.0, 0.5
        for t in np.linspace(0.05, 0.80, 76):
            p = apply_threshold(probs_val, enrolled_idx, t)
            s = f1_score(y_val, p, labels=[enrolled_idx], average=None)[0]
            if s > best_f1:
                best_f1, best_t = s, t
        tau = round(best_t, 2)
        preds_rec = apply_threshold(pipe.predict_proba(X_te_s),
                                     enrolled_idx, tau)
        macro_rec = round(f1_score(y_test, preds_rec, average='macro'), 4)
        enrolled_rec = round(f1_score(y_test, preds_rec,
                                       labels=[enrolled_idx],
                                       average=None)[0], 4)
        results['recommended_macro'].append(macro_rec)
        results['recommended_enrolled'].append(enrolled_rec)
        results['tau_values'].append(tau)

        # 3) Leaky SMOTE pipeline
        scaler2 = StandardScaler()
        X_all_e = feature_engineering(X)
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X_all_e, y)
        X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
            X_res, y_res, test_size=0.15, random_state=seed, stratify=y_res)
        X_tr_ls = scaler2.fit_transform(X_tr_l)
        X_te_ls = scaler2.transform(X_te_l)
        clf_leak = make_rf()
        clf_leak.fit(X_tr_ls, y_tr_l)
        preds_l = clf_leak.predict(X_te_ls)
        enrolled_l = round(f1_score(y_te_l, preds_l,
                                     labels=[enrolled_idx],
                                     average=None)[0], 4)
        results['leaky_enrolled'].append(enrolled_l)

        # 4) Clean SMOTE (post-split)
        smote_clean = SMOTE(random_state=42)
        X_tr_sm, y_tr_sm = smote_clean.fit_resample(X_tr_s, y_train)
        clf_csm = make_rf()
        clf_csm.fit(X_tr_sm, y_tr_sm)
        preds_csm = clf_csm.predict(X_te_s)
        enrolled_csm = round(f1_score(y_test, preds_csm,
                                       labels=[enrolled_idx],
                                       average=None)[0], 4)
        results['clean_smote_enrolled'].append(enrolled_csm)

        # 5) Inflation percentage
        infl = round((enrolled_l - enrolled_csm) / enrolled_csm * 100, 1)
        results['inflation_pct'].append(infl)

        print(f"  Clean RF: M={macro}, E={enrolled}")
        print(f"  Recommended: M={macro_rec}, E={enrolled_rec}, tau={tau}")
        print(f"  Leaky: E={enrolled_l}, Clean SMOTE: E={enrolled_csm}")
        print(f"  Inflation: {infl}%")

    # Summary
    print("\n=== MULTI-SEED STABILITY SUMMARY ===")
    for key in results:
        vals = results[key]
        mean = np.mean(vals)
        std = np.std(vals)
        print(f"{key}: mean={mean:.4f} +/- {std:.4f}  "
              f"[min={np.min(vals):.4f}, max={np.max(vals):.4f}]")

    print("\n=== KEY CLAIM VERIFICATION ===")
    all_infl = all(x > 40 for x in results['inflation_pct'])
    all_tau = all(x < 0.5 for x in results['tau_values'])
    all_rec = all(r > c for r, c in zip(results['recommended_enrolled'],
                                         results['clean_rf_enrolled']))
    print(f"Inflation > 40% in ALL seeds?  {all_infl}  "
          f"(values: {results['inflation_pct']})")
    print(f"tau < 0.5 in ALL seeds?        {all_tau}  "
          f"(values: {results['tau_values']})")
    print(f"Threshold improves Enrolled in ALL seeds?  {all_rec}")

    # Save for paper
    stability = {
        'seeds': seeds,
        'clean_rf_enrolled': {
            'mean': round(np.mean(results['clean_rf_enrolled']), 4),
            'std': round(np.std(results['clean_rf_enrolled']), 4),
        },
        'recommended_enrolled': {
            'mean': round(np.mean(results['recommended_enrolled']), 4),
            'std': round(np.std(results['recommended_enrolled']), 4),
        },
        'tau_values': {
            'mean': round(np.mean(results['tau_values']), 2),
            'std': round(np.std(results['tau_values']), 2),
            'all_below_0.5': all_tau,
        },
        'inflation_pct': {
            'mean': round(np.mean(results['inflation_pct']), 1),
            'std': round(np.std(results['inflation_pct']), 1),
            'all_above_40': all_infl,
        },
    }

    # Append to results.json
    with open('results.json') as f:
        data = json.load(f)
    data['stability_analysis'] = stability
    with open('results.json', 'w') as f:
        json.dump(data, f, indent=2)
    print("\nStability results saved to results.json")


if __name__ == '__main__':
    main()
