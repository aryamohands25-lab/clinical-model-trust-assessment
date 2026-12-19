"""End-to-end trust assessment. Usage: python -m src.run_assessment --patient SYN0504"""
import argparse
import json
from pathlib import Path

from .data import FEATURES, make_dataset
from .explain import (global_importance, plot_local, plot_summary, shap_values, site_importance)
from .fairness import gaps, leave_one_site_out, site_metrics
from .privacy import k_anonymity, membership_inference_auc
from .train import overall_auc, split, train_model
from .report import write_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="SYN0504")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)

    df = make_dataset(seed=a.seed)
    train, test = split(df, a.seed, force_test_id=a.patient)
    model = train_model(train, a.seed)

    res = {"auroc_train": overall_auc(model, train), "auroc_test": overall_auc(model, test)}

    sv, explainer = shap_values(model, test[FEATURES])
    gi = global_importance(sv)
    si = site_importance(sv, test.site)
    plot_summary(sv, test[FEATURES], out / "figures/shap_summary.png")

    pat = test[test.patient_id == a.patient]
    if pat.empty:
        pat = test.iloc[[0]]
        print(f"{a.patient} not in test split; using {pat.patient_id.iloc[0]}")
    i = test.index.get_loc(pat.index[0])
    base = float(explainer.expected_value if not hasattr(explainer.expected_value, "__len__")
                 else explainer.expected_value[-1])
    risk = float(model.predict_proba(pat[FEATURES])[0, 1])
    plot_local(sv[i], pat[FEATURES].iloc[0], base, out / "figures/patient_shap.png",
               f"{pat.patient_id.iloc[0]} predicted risk {risk:.2f}")
    local = dict(patient=pat.patient_id.iloc[0], risk=risk, true_outcome=int(pat.outcome.iloc[0]),
                 top_drivers={FEATURES[j]: float(sv[i][j]) for j in abs(sv[i]).argsort()[::-1][:3]})

    sm = site_metrics(model, test)
    fair = dict(gaps=gaps(sm), loso=leave_one_site_out(df, lambda d: train_model(d, a.seed)))
    priv = dict(mia_auc=membership_inference_auc(model, train, test),
                k_anon=k_anonymity(df))

    write_report(out / "trust_assessment.md", res, gi, si, local, sm, fair, priv)
    (out / "metrics.json").write_text(json.dumps(
        dict(performance=res, local=local, fairness_gaps=fair["gaps"],
             loso=fair["loso"].auroc.to_dict(), privacy=priv), indent=2, default=float))
    sm.to_csv(out / "site_metrics.csv")
    print((out / "trust_assessment.md").read_text())


if __name__ == "__main__":
    main()
