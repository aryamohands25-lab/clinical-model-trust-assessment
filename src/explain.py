"""Explainability: global + local SHAP."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from .data import FEATURES


def _vals(sv):
    sv = np.array(sv[1] if isinstance(sv, list) else sv)
    return sv[..., 1] if sv.ndim == 3 else sv


def shap_values(model, X):
    explainer = shap.TreeExplainer(model)
    return _vals(explainer.shap_values(X)), explainer


def global_importance(sv):
    return (pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
            .rename("mean_abs_shap"))


def site_importance(sv, sites):
    d = pd.DataFrame(np.abs(sv), columns=FEATURES)
    d["site"] = np.asarray(sites)
    return d.groupby("site").mean()


def plot_summary(sv, X, path):
    shap.summary_plot(sv, X, show=False)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_local(sv_row, x_row, base, path, title):
    order = np.argsort(np.abs(sv_row))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([f"{FEATURES[i]} = {x_row.iloc[i]:.2f}" for i in order], sv_row[order],
            color=["#d62728" if v > 0 else "#1f77b4" for v in sv_row[order]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"{title}\nbase log-odds {base:.2f}")
    ax.set_xlabel("SHAP contribution (log-odds)")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
