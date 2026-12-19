"""Site-level fairness / generalisation audit."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from .data import FEATURES


def site_metrics(model, df, threshold=0.5):
    p = model.predict_proba(df[FEATURES])[:, 1]
    d = df.assign(p=p, pred=(p >= threshold).astype(int))
    rows = []
    for s, g in d.groupby("site"):
        pos, neg = g[g.outcome == 1], g[g.outcome == 0]
        rows.append(dict(
            site=s, n=len(g), prevalence=g.outcome.mean(),
            auroc=roc_auc_score(g.outcome, g.p) if g.outcome.nunique() > 1 else np.nan,
            selection_rate=g.pred.mean(),
            tpr=pos.pred.mean() if len(pos) else np.nan,
            fpr=neg.pred.mean() if len(neg) else np.nan,
            brier=brier_score_loss(g.outcome, g.p),
            mean_pred_minus_observed=g.p.mean() - g.outcome.mean()))
    return pd.DataFrame(rows).set_index("site")


def gaps(m):
    return {"auroc_gap": m.auroc.max() - m.auroc.min(),
            "tpr_gap (equal opportunity)": m.tpr.max() - m.tpr.min(),
            "fpr_gap": m.fpr.max() - m.fpr.min(),
            "selection_rate_gap (demographic parity)": m.selection_rate.max() - m.selection_rate.min(),
            "calibration_gap": m.mean_pred_minus_observed.abs().max()}


def leave_one_site_out(df, train_fn):
    """Train without a site, test on it: simulates deployment at a new hospital."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for s in sorted(df.site.unique()):
        m = train_fn(df[df.site != s])
        te = df[df.site == s]
        rows.append(dict(held_out_site=s,
                         auroc=roc_auc_score(te.outcome, m.predict_proba(te[FEATURES])[:, 1])))
    return pd.DataFrame(rows).set_index("held_out_site")
