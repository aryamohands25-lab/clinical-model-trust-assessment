from src.data import FEATURES, make_dataset
from src.explain import shap_values
from src.fairness import site_metrics
from src.privacy import k_anonymity, membership_inference_auc
from src.train import split, train_model


def _setup():
    df = make_dataset(n=1500)
    tr, te = split(df)
    return df, tr, te, train_model(tr)


def test_dataset_shape():
    df = make_dataset(n=500)
    assert df.patient_id.is_unique and df.site.nunique() == 4


def test_shap_shape():
    _, _, te, m = _setup()
    sv, _ = shap_values(m, te[FEATURES])
    assert sv.shape == (len(te), len(FEATURES))


def test_fairness_and_privacy_ranges():
    df, tr, te, m = _setup()
    assert len(site_metrics(m, te)) == 4
    assert 0.3 <= membership_inference_auc(m, tr, te) <= 1.0
    assert k_anonymity(df)["min_k"] >= 1
