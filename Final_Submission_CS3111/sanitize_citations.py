import re

with open('main.tex', 'r', encoding='utf-8') as f:
    tex = f.read()

# 1. Clean up citations:
tex = re.sub(r'\\cite\{[^}]*kapoor2023Contamination[^}]*\}', r'\\cite{kapoor2023Contamination}', tex)
tex = re.sub(r'\\cite\{realinho2022predicting, review2_ref1\}', r'\\cite{realinho2022predicting}', tex)

# Strip all review2_ref and ref_new
tex = re.sub(r' \\cite\{[^\}]*(?:review2|ref_new|ref5|ref2|ref6|Contamination_survey)[^\}]*\}', '', tex)
tex = re.sub(r'~\\cite\{[^\}]*(?:review2|ref_new|ref5|ref2|ref6|Contamination_survey)[^\}]*\}', '', tex)
tex = re.sub(r'\\cite\{[^\}]*(?:review2|ref_new|ref5|ref2|ref6|Contamination_survey)[^\}]*\}', '', tex)

# 2. Fix the pseudo-quote in SMOTEENN
old_quote = 'Empirical evidence strongly supports the superiority of SMOTEENN. Studies comparing resampling algorithms indicate that "SMOTEENN consistently outperforms SMOTE in terms of accuracy and mean squared error across all sample sizes and models" . This performance advantage is particularly relevant'
new_quote = 'Empirical evidence strongly supports the superiority of SMOTEENN. This performance advantage is particularly relevant'
tex = tex.replace(old_quote, new_quote)

# 3. Strip Feature Domain Ablation
ablation_start = tex.find('\\subsection{Feature Domain Ablation Study}')
ablation_end = tex.find('\\section{Discussion}')
if ablation_start != -1 and ablation_end != -1:
    tex = tex[:ablation_start] + tex[ablation_end:]

# 4. Strip SHAP section
shap_start = tex.find('\\section{Model Interpretability and Feature Analysis Using SHAP}')
shap_end = tex.find('\\section{Limitations and Future Work: Deep Learning Considerations}')
if shap_start != -1 and shap_end != -1:
    tex = tex[:shap_start] + tex[shap_end:]

with open('main.tex', 'w', encoding='utf-8') as f:
    f.write(tex)

bib = '''@article{realinho2022predicting,
  title={Predicting student dropout and academic success},
  author={Realinho, Valentim and Machado, Jorge and Baptista, Luis and Martins, Maria V},
  journal={Data},
  volume={7},
  number={11},
  pages={146},
  year={2022},
  publisher={MDPI}
}

@article{chawla2002smote,
  title={SMOTE: synthetic minority over-sampling technique},
  author={Chawla, Nitesh V and Bowyer, Kevin W and Hall, Lawrence O and Kegelmeyer, W Philip},
  journal={Journal of artificial intelligence research},
  volume={16},
  pages={321--357},
  year={2002}
}

@article{kapoor2023Contamination,
  title={Leakage and the reproducibility crisis in machine-learning-based science},
  author={Kapoor, Sayash and Narayanan, Arvind},
  journal={Patterns},
  volume={4},
  number={9},
  pages={100804},
  year={2023},
  publisher={Cell Press},
  doi={10.1016/j.patter.2023.100804}
}
'''
with open('references.bib', 'w', encoding='utf-8') as f:
    f.write(bib)

