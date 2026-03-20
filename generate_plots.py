import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_and_save_plots():
    if not os.path.exists('data.csv'):
        print("data.csv not found.")
        return

    df = pd.read_csv('data.csv', sep=';')
    target_col = 'Target' if 'Target' in df.columns else df.columns[-1]

    # Plot 1: Class Distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x=target_col, order=['Graduate', 'Dropout', 'Enrolled'], palette='viridis')
    plt.title("Distribution of Student Status")
    plt.ylabel("Number of Students")
    plt.xlabel("Target Class")
    plt.tight_layout()
    plt.savefig('class_distribution.pdf', format='pdf')
    plt.close()

    # Feature Engineering for Plot 2
    df_eng = df.copy()
    df_eng['Grade_Trend'] = df_eng['Curricular units 2nd sem (grade)'] - df_eng['Curricular units 1st sem (grade)']

    # Plot 2: Density overlap
    plt.figure(figsize=(7, 4))
    sns.kdeplot(data=df_eng, x='Grade_Trend', hue=target_col, fill=True, palette='viridis', common_norm=False)
    plt.title("Density Distribution of Grade Trend by Status")
    plt.xlabel("Grade Shift (Sem 2 - Sem 1)")
    plt.axvline(0, color='red', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('grade_trend_density.pdf', format='pdf')
    plt.close()

if __name__ == "__main__":
    generate_and_save_plots()
    print("Plots saved successfully as PDFs for LaTeX.")
