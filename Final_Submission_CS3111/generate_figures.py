"""
Generate all publication-quality figures for the IEEE paper.
Outputs 5 PDF files used by main.tex.
"""
import pandas as pd
import numpy as np
import json
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# ---------- Shared config ----------
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
})

COLORS = {
    'primary': '#2563EB',
    'secondary': '#F59E0B',
    'accent': '#10B981',
    'danger': '#EF4444',
    'muted': '#6B7280',
    'engineered': '#8B5CF6',
}


def load_and_prepare():
    """Load data and prepare the strict 70/15/15 split."""
    df = pd.read_csv('data.csv', sep=';')
    le = LabelEncoder()
    y = le.fit_transform(df['Target'])
    X = df.drop(columns=['Target'])
    enrolled_idx = int(list(le.classes_).index('Enrolled'))

    X_train_f, X_test, y_train_f, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_f, y_train_f, test_size=0.1765, random_state=42,
        stratify=y_train_f)

    return X_train, X_val, X_test, y_train, y_val, y_test, le, enrolled_idx, X, y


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
    return RandomForestClassifier(
        random_state=42, n_estimators=300, max_depth=12,
        class_weight='balanced')


def _apply_threshold(probs, target_idx, tau):
    preds = []
    n_classes = probs.shape[1]
    others = [i for i in range(n_classes) if i != target_idx]
    for p in probs:
        if p[target_idx] > tau:
            preds.append(target_idx)
        else:
            preds.append(others[int(np.argmax(p[others]))])
    return preds


# ===================================================================
# Figure 1: Algorithm Benchmarking Bar Chart
# ===================================================================
def fig_algorithm_benchmark():
    print("Generating: algorithm_benchmark.pdf ...")
    with open('results.json') as f:
        results = json.load(f)

    bench = results['algorithm_benchmark']
    names = list(bench.keys())
    macro = [bench[n]['macro_f1'] for n in names]
    enrolled = [bench[n]['enrolled_f1'] for n in names]

    # Short display names
    short = ['LR', 'KNN', 'DT', 'SVM', 'RF', 'XGB', 'LGBM']

    x = np.arange(len(names))
    width = 0.32

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    bars1 = ax.bar(x - width/2, macro, width, label='Macro F1',
                   color=COLORS['primary'], edgecolor='white', linewidth=0.5)
    bars2 = ax.bar(x + width/2, enrolled, width, label='Enrolled F1',
                   color=COLORS['secondary'], edgecolor='white', linewidth=0.5)

    ax.set_ylabel('F1-Score')
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylim(0, 0.85)
    ax.legend(loc='upper left', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # Annotate RF bars (best Enrolled F1)
    rf_idx = names.index('Random Forest')
    for bar in [bars1[rf_idx], bars2[rf_idx]]:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.01,
                f'{h:.3f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

    plt.tight_layout()
    plt.savefig('algorithm_benchmark.pdf', bbox_inches='tight')
    plt.close()
    print("  -> algorithm_benchmark.pdf saved.")


# ===================================================================
# Figure 2: Feature Importance
# ===================================================================
def fig_feature_importance():
    print("Generating: feature_importance_chart.pdf ...")
    X_train, X_val, X_test, y_train, y_val, y_test, le, enrolled_idx, _, _ = load_and_prepare()

    X_tr_e = feature_engineering(X_train)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_e)

    clf = make_rf()
    clf.fit(X_tr_s, y_train)

    importances = clf.feature_importances_
    feature_names = list(X_tr_e.columns)
    engineered = {'GPR', 'AM', 'CER', 'Tuition_Impact'}

    # Sort and take top 15
    indices = np.argsort(importances)[::-1][:15]
    top_names = [feature_names[i] for i in indices]
    top_imp = importances[indices]

    # Shorten long names
    short_names = []
    for n in top_names:
        n = n.replace('Curricular units ', 'CU ')
        n = n.replace('Tuition fees up to date', 'Tuition Fees')
        n = n.replace('Application mode', 'App Mode')
        short_names.append(n)

    colors = [COLORS['engineered'] if feature_names[indices[i]] in engineered
              else COLORS['primary'] for i in range(len(indices))]

    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    y_pos = np.arange(len(top_names))
    ax.barh(y_pos, top_imp[::-1], color=colors[::-1], edgecolor='white', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names[::-1], fontsize=7.5)
    ax.set_xlabel('Importance')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=COLORS['engineered'], label='Engineered Feature'),
                       Patch(facecolor=COLORS['primary'], label='Original Feature')]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=7.5, framealpha=0.9)

    plt.tight_layout()
    plt.savefig('feature_importance_chart.pdf', bbox_inches='tight')
    plt.close()
    print("  -> feature_importance_chart.pdf saved.")


# ===================================================================
# Figure 3: Threshold Sweep Curve
# ===================================================================
def fig_threshold_sweep():
    print("Generating: threshold_sweep.pdf ...")
    X_train, X_val, X_test, y_train, y_val, y_test, le, enrolled_idx, _, _ = load_and_prepare()

    X_tr_e = feature_engineering(X_train)
    X_va_e = feature_engineering(X_val)
    X_te_e = feature_engineering(X_test)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_e)
    X_va_s = scaler.transform(X_va_e)
    X_te_s = scaler.transform(X_te_e)

    # Pipeline 1: No resampling
    pipe_clean = ImbPipeline([('clf', make_rf())])
    pipe_clean.fit(X_tr_s, y_train)

    # Pipeline 2: SMOTEENN
    pipe_smote = ImbPipeline([('smoteenn', SMOTEENN(random_state=42)), ('clf', make_rf())])
    pipe_smote.fit(X_tr_s, y_train)

    thresholds = np.linspace(0.05, 0.80, 76)
    f1_clean = []
    f1_smote = []

    for t in thresholds:
        # Clean pipeline on TEST set
        preds_c = _apply_threshold(pipe_clean.predict_proba(X_te_s), enrolled_idx, t)
        f1_c = f1_score(y_test, preds_c, labels=[enrolled_idx], average=None)[0]
        f1_clean.append(f1_c)

        # SMOTEENN pipeline on TEST set
        preds_s = _apply_threshold(pipe_smote.predict_proba(X_te_s), enrolled_idx, t)
        f1_s = f1_score(y_test, preds_s, labels=[enrolled_idx], average=None)[0]
        f1_smote.append(f1_s)

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.plot(thresholds, f1_clean, color=COLORS['primary'], linewidth=2,
            label='No Resampling (RF)', zorder=3)
    ax.plot(thresholds, f1_smote, color=COLORS['danger'], linewidth=2,
            linestyle='--', label='SMOTEENN (RF)', zorder=3)
    ax.axvline(x=0.50, color=COLORS['muted'], linestyle=':', linewidth=1.2,
               label='Default τ = 0.50', zorder=2)

    # Mark peaks
    best_clean_idx = np.argmax(f1_clean)
    best_smote_idx = np.argmax(f1_smote)
    ax.scatter([thresholds[best_clean_idx]], [f1_clean[best_clean_idx]],
               color=COLORS['primary'], s=60, zorder=5, edgecolors='black', linewidth=0.8)
    ax.scatter([thresholds[best_smote_idx]], [f1_smote[best_smote_idx]],
               color=COLORS['danger'], s=60, zorder=5, edgecolors='black', linewidth=0.8)

    ax.annotate(f'τ={thresholds[best_clean_idx]:.2f}',
                xy=(thresholds[best_clean_idx], f1_clean[best_clean_idx]),
                xytext=(thresholds[best_clean_idx]+0.08, f1_clean[best_clean_idx]+0.03),
                fontsize=7.5, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='black', lw=0.8))
    ax.annotate(f'τ={thresholds[best_smote_idx]:.2f}',
                xy=(thresholds[best_smote_idx], f1_smote[best_smote_idx]),
                xytext=(thresholds[best_smote_idx]+0.08, f1_smote[best_smote_idx]+0.03),
                fontsize=7.5, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='black', lw=0.8))

    ax.set_xlabel('Threshold τ')
    ax.set_ylabel('Enrolled F1-Score')
    ax.legend(loc='lower left', fontsize=8, framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_xlim(0.03, 0.82)

    plt.tight_layout()
    plt.savefig('threshold_sweep.pdf', bbox_inches='tight')
    plt.close()
    print("  -> threshold_sweep.pdf saved.")


# ===================================================================
# Figure 4: Confusion Matrix Heatmap (Recommended Pipeline)
# ===================================================================
def fig_confusion_matrix():
    print("Generating: confusion_matrix_recommended.pdf ...")
    X_train, X_val, X_test, y_train, y_val, y_test, le, enrolled_idx, _, _ = load_and_prepare()

    X_tr_e = feature_engineering(X_train)
    X_va_e = feature_engineering(X_val)
    X_te_e = feature_engineering(X_test)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_e)
    X_va_s = scaler.transform(X_va_e)
    X_te_s = scaler.transform(X_te_e)

    pipe = ImbPipeline([('clf', make_rf())])
    pipe.fit(X_tr_s, y_train)

    # Find threshold
    best_f1, best_t = 0.0, 0.5
    probs_val = pipe.predict_proba(X_va_s)
    for t in np.linspace(0.05, 0.80, 76):
        preds = _apply_threshold(probs_val, enrolled_idx, t)
        score = f1_score(y_val, preds, labels=[enrolled_idx], average=None)[0]
        if score > best_f1:
            best_f1, best_t = score, t
    tau = round(best_t, 2)

    preds = _apply_threshold(pipe.predict_proba(X_te_s), enrolled_idx, tau)
    cm = confusion_matrix(y_test, preds)

    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_,
                linewidths=0.8, linecolor='white',
                cbar_kws={'shrink': 0.8}, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')

    plt.tight_layout()
    plt.savefig('confusion_matrix_recommended.pdf', bbox_inches='tight')
    plt.close()
    print(f"  -> confusion_matrix_recommended.pdf saved (τ={tau}).")


# ===================================================================
# Figure 5: Leakage Comparison Bar Chart
# ===================================================================
def fig_leakage_comparison():
    print("Generating: leakage_comparison.pdf ...")
    with open('results.json') as f:
        results = json.load(f)

    labels = ['Macro F1', 'Enrolled F1']
    clean_vals = [results['clean_rf_smote']['macro_f1'],
                  results['clean_rf_smote']['enrolled_f1']]
    leaky_vals = [results['leaky']['macro_f1'],
                  results['leaky']['enrolled_f1']]

    x = np.arange(len(labels))
    width = 0.3

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    bars1 = ax.bar(x - width/2, clean_vals, width, label='Clean (Post-Split SMOTE)',
                   color=COLORS['accent'], edgecolor='white', linewidth=0.5)
    bars2 = ax.bar(x + width/2, leaky_vals, width, label='Leaky (Pre-Split SMOTE)',
                   color=COLORS['danger'], edgecolor='white', linewidth=0.5)

    # Annotate values
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.01,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # Draw inflation arrow on Enrolled F1
    ax.annotate('', xy=(x[1] + width/2, leaky_vals[1] - 0.01),
                xytext=(x[1] - width/2, clean_vals[1] - 0.01),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5, connectionstyle='arc3,rad=-.3'))
    ax.text(x[1], (clean_vals[1] + leaky_vals[1])/2 - 0.06, '+57%',
            ha='center', fontsize=9, fontweight='bold', color=COLORS['danger'])

    ax.set_ylabel('F1-Score')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.95)
    ax.legend(loc='upper left', fontsize=8, framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig('leakage_comparison.pdf', bbox_inches='tight')
    plt.close()
    print("  -> leakage_comparison.pdf saved.")


# ===================================================================
# Figure 6: Class Distribution Bar Chart
# ===================================================================
def fig_class_distribution():
    print("Generating: class_distribution.pdf ...")
    df = pd.read_csv('data.csv', sep=';')
    counts = df['Target'].value_counts()
    # Order: Graduate, Dropout, Enrolled
    order = ['Graduate', 'Dropout', 'Enrolled']
    vals = [counts[c] for c in order]
    pcts = [v / sum(vals) * 100 for v in vals]

    colors_bar = [COLORS['primary'], COLORS['danger'], COLORS['secondary']]

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    bars = ax.bar(order, vals, color=colors_bar, edgecolor='white', linewidth=0.5)

    for bar, pct in zip(bars, pcts):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., h + 30,
                f'{h:,}\n({pct:.0f}%)', ha='center', va='bottom',
                fontsize=8, fontweight='bold')

    ax.set_ylabel('Number of Students')
    ax.set_ylim(0, max(vals) * 1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig('class_distribution.pdf', bbox_inches='tight')
    plt.close()
    print("  -> class_distribution.pdf saved.")


# ===================================================================
if __name__ == '__main__':
    fig_class_distribution()
    fig_algorithm_benchmark()
    fig_feature_importance()
    fig_threshold_sweep()
    fig_confusion_matrix()
    fig_leakage_comparison()
    print("\nAll figures generated successfully!")
