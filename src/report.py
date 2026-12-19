def _tbl(df, fmt="{:.3f}"):
    return df.round(3).to_markdown() if hasattr(df, "to_markdown") and _has_tab() else "```\n" + df.round(3).to_string() + "\n```"


def _has_tab():
    try:
        import tabulate  # noqa
        return True
    except ImportError:
        return False


def write_report(path, res, gi, si, local, sm, fair, priv):
    g = fair["gaps"]; mia = priv["mia_auc"]; k = priv["k_anon"]
    loso = fair["loso"].auroc
    flags = []
    if g["auroc_gap"] > 0.05: flags.append("site AUROC gap above 0.05")
    if g["tpr_gap (equal opportunity)"] > 0.10: flags.append("sensitivity differs by more than 10 points across sites")
    if g["calibration_gap"] > 0.03: flags.append("calibration drift at one or more sites")
    if mia > 0.60: flags.append("membership-inference AUC above 0.60")
    if k["pct_rows_k_lt_5"] > 5: flags.append("more than 5% of records sit in groups smaller than 5")
    verdict = ("CONDITIONAL: do not deploy without mitigation. Flags: " + "; ".join(flags)) if flags \
        else "PASS: no pre-set trust thresholds breached."
    top = ", ".join(f"{n} ({v:.2f})" for n, v in gi.head(3).items())
    drv = ", ".join(f"{n} ({v:+.2f})" for n, v in local["top_drivers"].items())
    txt = f"""# Clinical Model Trust Assessment

Synthetic multi-site cohort; no real patient data. Model: gradient boosting classifier.

## Verdict
**{verdict}**

## 1. Performance
Train AUROC {res['auroc_train']:.3f}, test AUROC {res['auroc_test']:.3f}.

## 2. Explainability (SHAP)
Top global drivers (mean |SHAP|, log-odds): {top}. See `figures/shap_summary.png`.

Individual case {local['patient']}: predicted risk {local['risk']:.2f}, observed outcome {local['true_outcome']}.
Main contributors: {drv}. See `figures/patient_shap.png`.

Mean |SHAP| by site:

{_tbl(si)}

## 3. Fairness across sites
{_tbl(sm)}

Gaps: {', '.join(f'{k_}: {v:.3f}' for k_, v in g.items())}.

Leave-one-site-out AUROC (new-hospital deployment proxy):

{_tbl(loso.to_frame())}

## 4. Privacy
Membership-inference attack AUC: {mia:.3f} (0.5 = no leakage).
Quasi-identifier groups (age band, sex, site): min k = {k['min_k']}, {k['pct_rows_k_lt_5']:.1f}% of records in groups smaller than 5, {k['n_equivalence_classes']} groups.

## 5. Recommendations
- Recalibrate per site before deployment and monitor site-level calibration monthly.
- Report site-stratified sensitivity and false-positive rate with every model release.
- Keep SHAP explanations as decision support only; do not present them as causal.
- Suppress or generalise small quasi-identifier groups before sharing outputs; consider regularisation or differential privacy if attack AUC rises.
- Clinician review for patients whose top drivers are lab values with known site offsets (lactate, creatinine).

## Limitations
Synthetic data; a single train/test split; confidence-based attack only; fairness is assessed by site, not by protected attributes such as sex or ethnicity.
"""
    path.write_text(txt)
