# \# Clinical Model Trust Assessment

# 

# !\[tests](https://github.com/aryamohands25-lab/clinical-model-trust-assessment/actions/workflows/tests.yml/badge.svg)

# 

# Evaluating whether a clinical ML model can be trusted before deployment, across three questions:

# 

# 1\. \*\*Explainability\*\*: why does the model predict what it predicts? (SHAP, global and per-patient)

# 2\. \*\*Fairness across sites\*\*: does it work equally well at every hospital? (per-site AUROC, sensitivity, false-positive rate, calibration, leave-one-site-out)

# 3\. \*\*Privacy\*\*: can the model or its outputs leak who was in the training data? (membership-inference attack, k-anonymity of quasi-identifiers)

# 

# The pipeline ends with an auto-generated \*\*trust assessment report\*\* with a verdict and recommendations.

# 

# \*\*Stack:\*\* Python, scikit-learn, SHAP, pandas, matplotlib, pytest

# 

# > All data is \*\*synthetic\*\* (4 simulated hospital sites with different case-mix and lab offsets). No real patient data is used or included.

# 

# \## Quick start

# 

# ```bash

# git clone https://github.com/aryamohands25-lab/clinical-model-trust-assessment.git

# cd clinical-model-trust-assessment

# python -m venv .venv

# ```

# 

# Activate the environment:

# 

# ```bash

# \# Windows (PowerShell)

# .venv\\Scripts\\Activate.ps1

# 

# \# macOS / Linux

# source .venv/bin/activate

# ```

# 

# Install, run and test:

# 

# ```bash

# pip install -r requirements.txt

# python -m src.run\_assessment --patient SYN0504

# python -m pytest

# ```

# 

# Outputs land in `reports/`: `trust\_assessment.md`, `metrics.json`, `site\_metrics.csv`, `figures/shap\_summary.png`, `figures/patient\_shap.png`.

# 

# \## Project structure

# 

# ```

# src/

# &#x20; data.py            synthetic multi-site cohort generator

# &#x20; train.py           split + gradient boosting model

# &#x20; explain.py         SHAP global/site/local explanations and plots

# &#x20; fairness.py        per-site metrics, gaps, leave-one-site-out

# &#x20; privacy.py         membership inference + k-anonymity

# &#x20; report.py          builds the markdown assessment

# &#x20; run\_assessment.py  CLI entry point

# tests/test\_pipeline.py

# reports/             generated results (committed as an example run)

# ```

# 

# \## Method

# 

# | Area | Checks | Flag threshold |

# |---|---|---|

# | Explainability | mean abs SHAP (global and by site), bar plot of contributions for one patient | n/a (interpretive) |

# | Fairness | AUROC, TPR (equal opportunity), FPR, selection rate (demographic parity), calibration by site | AUROC gap > 0.05, TPR gap > 0.10, calibration gap > 0.03 |

# | Generalisation | train on three sites, test on the fourth | compare with in-site AUROC |

# | Privacy | confidence-based membership inference AUC; k-anonymity on age band, sex, site | attack AUC > 0.60; > 5% of records with k < 5 |

# 

# \## Example findings (seed 42)

# 

# \- Test AUROC about 0.77; top drivers are lactate, age and systolic BP.

# \- Site AUROC ranges from about 0.66 (Site\_A) to 0.83 (Site\_D), and sensitivity at a 0.5 threshold ranges from about 8% to 38%, so the verdict is \*\*conditional: do not deploy without per-site recalibration or threshold tuning\*\*.

# \- Membership-inference AUC is close to 0.5 and no quasi-identifier group is smaller than 5, so privacy risk is low for this model.

# 

# !\[SHAP summary](reports/figures/shap\_summary.png)

# 

# !\[Individual patient explanation](reports/figures/patient\_shap.png)

# 

# Re-run the pipeline to see exact numbers in `reports/trust\_assessment.md`.

# 

# \## Limitations

# 

# Synthetic data; single train/test split; one simple attack for privacy; fairness is assessed by site rather than by protected attributes such as sex or ethnicity; SHAP explains the model, not causal clinical mechanisms.

# 

# \## Author

# 

# Arya Mohan G. · MSc Data Science and Bio-AI, Digital University Kerala · \[LinkedIn](https://linkedin.com/in/arya-mohan-g-5575bb335) · \[GitHub](https://github.com/aryamohands25-lab)

# 

# Licensed under MIT.

