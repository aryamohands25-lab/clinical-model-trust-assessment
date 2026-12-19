# Clinical Model Trust Assessment

Synthetic multi-site cohort; no real patient data. Model: gradient boosting classifier.

## Verdict
**CONDITIONAL: do not deploy without mitigation. Flags: site AUROC gap above 0.05; sensitivity differs by more than 10 points across sites; calibration drift at one or more sites**

## 1. Performance
Train AUROC 0.819, test AUROC 0.768.

## 2. Explainability (SHAP)
Top global drivers (mean |SHAP|, log-odds): lactate (0.49), age (0.36), systolic_bp (0.29). See `figures/shap_summary.png`.

Individual case SYN0504: predicted risk 0.13, observed outcome 0.
Main contributors: age (+0.51), heart_rate (-0.28), systolic_bp (+0.16). See `figures/patient_shap.png`.

Mean |SHAP| by site:

| site   |   age |   sex |   heart_rate |   systolic_bp |   lactate |   creatinine |   wbc |   temperature |
|:-------|------:|------:|-------------:|--------------:|----------:|-------------:|------:|--------------:|
| Site_A | 0.346 | 0.013 |        0.271 |         0.281 |     0.455 |        0.274 |     0 |             0 |
| Site_B | 0.349 | 0.014 |        0.273 |         0.298 |     0.489 |        0.28  |     0 |             0 |
| Site_C | 0.349 | 0.013 |        0.272 |         0.296 |     0.476 |        0.276 |     0 |             0 |
| Site_D | 0.433 | 0.014 |        0.286 |         0.313 |     0.604 |        0.362 |     0 |             0 |

## 3. Fairness across sites
| site   |   n |   prevalence |   auroc |   selection_rate |   tpr |   fpr |   brier |   mean_pred_minus_observed |
|:-------|----:|-------------:|--------:|-----------------:|------:|------:|--------:|---------------------------:|
| Site_A | 412 |        0.097 |   0.662 |            0.022 | 0.075 | 0.016 |   0.09  |                      0.028 |
| Site_B | 365 |        0.151 |   0.796 |            0.06  | 0.236 | 0.029 |   0.104 |                      0.022 |
| Site_C | 237 |        0.152 |   0.728 |            0.038 | 0.194 | 0.01  |   0.109 |                     -0.029 |
| Site_D | 186 |        0.285 |   0.825 |            0.145 | 0.377 | 0.053 |   0.149 |                     -0.032 |

Gaps: auroc_gap: 0.162, tpr_gap (equal opportunity): 0.302, fpr_gap: 0.043, selection_rate_gap (demographic parity): 0.123, calibration_gap: 0.032.

Leave-one-site-out AUROC (new-hospital deployment proxy):

| held_out_site   |   auroc |
|:----------------|--------:|
| Site_A          |   0.71  |
| Site_B          |   0.743 |
| Site_C          |   0.745 |
| Site_D          |   0.784 |

## 4. Privacy
Membership-inference attack AUC: 0.509 (0.5 = no leakage).
Quasi-identifier groups (age band, sex, site): min k = 13, 0.0% of records in groups smaller than 5, 32 groups.

## 5. Recommendations
- Recalibrate per site before deployment and monitor site-level calibration monthly.
- Report site-stratified sensitivity and false-positive rate with every model release.
- Keep SHAP explanations as decision support only; do not present them as causal.
- Suppress or generalise small quasi-identifier groups before sharing outputs; consider regularisation or differential privacy if attack AUC rises.
- Clinician review for patients whose top drivers are lab values with known site offsets (lactate, creatinine).

## Limitations
Synthetic data; a single train/test split; confidence-based attack only; fairness is assessed by site, not by protected attributes such as sex or ethnicity.
