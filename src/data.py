"""Synthetic multi-site clinical dataset (no real patient data)."""
import numpy as np
import pandas as pd

FEATURES = ["age", "sex", "heart_rate", "systolic_bp", "lactate", "creatinine", "wbc", "temperature"]
SITES = ["Site_A", "Site_B", "Site_C", "Site_D"]


def make_dataset(n=4000, seed=42):
    """Four hospital sites with different case-mix and lab calibration offsets,
    so that site-level performance gaps and distribution shift are realistic."""
    rng = np.random.default_rng(seed)
    site = rng.choice(SITES, size=n, p=[0.35, 0.30, 0.20, 0.15])
    age_shift = pd.Series(site).map({"Site_A": 0, "Site_B": 4, "Site_C": -3, "Site_D": 8}).to_numpy()
    lab_offset = pd.Series(site).map({"Site_A": 0.0, "Site_B": 0.1, "Site_C": 0.0, "Site_D": 0.35}).to_numpy()

    age = np.clip(rng.normal(58 + age_shift, 15), 18, 95).round()
    sex = rng.integers(0, 2, n)
    heart_rate = rng.normal(85 + 0.1 * (age - 58), 14)
    systolic_bp = rng.normal(122 + 0.2 * (age - 58), 18)
    lactate = np.clip(rng.lognormal(0.3 + lab_offset, 0.45), 0.4, 12)
    creatinine = np.clip(rng.lognormal(0.0 + 0.004 * (age - 58) + lab_offset / 2, 0.35), 0.3, 8)
    wbc = np.clip(rng.normal(9.5, 3.5), 1, 35)
    temperature = rng.normal(37.2, 0.8)

    logit = (-2.6 + 0.035 * (age - 58) + 0.025 * (heart_rate - 85) - 0.02 * (systolic_bp - 122)
             + 0.9 * (lactate - 1.3) + 0.7 * (creatinine - 1.0) + 0.09 * (wbc - 9.5)
             + 0.4 * (temperature - 37.2))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(dict(age=age, sex=sex, heart_rate=heart_rate, systolic_bp=systolic_bp,
                           lactate=lactate, creatinine=creatinine, wbc=wbc, temperature=temperature))
    df.insert(0, "patient_id", [f"SYN{i:04d}" for i in range(n)])
    df["site"] = site
    df["outcome"] = y
    return df
