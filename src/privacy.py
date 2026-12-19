"""Privacy risk checks: membership inference + quasi-identifier uniqueness (k-anonymity)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .data import FEATURES


def membership_inference_auc(model, train_df, test_df, n=None, seed=0):
    """Confidence-based attack: score = probability assigned to the true label.
    AUC 0.5 = no leakage; >0.6 is a warning sign."""
    n = n or min(len(train_df), len(test_df))
    tr = train_df.sample(n, random_state=seed); te = test_df.sample(n, random_state=seed)

    def conf(d):
        p = model.predict_proba(d[FEATURES])[:, 1]
        return np.where(d.outcome == 1, p, 1 - p)

    scores = np.r_[conf(tr), conf(te)]
    labels = np.r_[np.ones(n), np.zeros(n)]
    return roc_auc_score(labels, scores)


def k_anonymity(df, quasi=("age_band", "sex", "site")):
    d = df.assign(age_band=pd.cut(df.age, [0, 40, 55, 70, 120], labels=False))
    sizes = d.groupby(list(quasi)).size()
    per_row = d.merge(sizes.rename("k"), left_on=list(quasi), right_index=True)["k"]
    return dict(min_k=int(per_row.min()), pct_rows_k_lt_5=float((per_row < 5).mean() * 100),
                n_equivalence_classes=int(len(sizes)))
