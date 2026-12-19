import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from .data import FEATURES


def split(df, seed=42, force_test_id=None):
    train, test = train_test_split(df, test_size=0.3, stratify=df["outcome"], random_state=seed)
    if force_test_id is not None and force_test_id in set(train.patient_id):
        row = train[train.patient_id == force_test_id]
        train, test = train.drop(row.index), test.pipe(lambda t: t._append(row))
    return train, test


def train_model(train_df, seed=42):
    model = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                       subsample=0.8, min_samples_leaf=30, random_state=seed)
    model.fit(train_df[FEATURES], train_df["outcome"])
    return model


def overall_auc(model, df):
    return roc_auc_score(df["outcome"], model.predict_proba(df[FEATURES])[:, 1])
