from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "age",
    "income",
    "employment_years",
    "debt_ratio",
    "credit_history_month",
    "num_open_credits",
    "num_late_payment",
    "loan_amount",
    "loan_term_months",
    "num_dependents",
]

TARGET_COLUMN = "default"

def generate_synthetic_credit_data(n_samples:2500, default_rate: 0.18, random_state: int = 42,) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    
    age = rng.integers(21,70,size = n_samples)

    income = rng.lognormal(mean = 10.5, sigma = 0.45, size = n_samples).clip(12_000,250_000)

    employment_years = np.clip(rng.normal(loc = (age - 22)*0.55, scale = 3.0),0,40)

    debt_ratio = rng.beta(2.2,5.5,size = n_samples)

    credit_history_months = np.clip(rng.normal(loc = (age -18)* 8, scale = 24),0,480).astype(int)

    num_pen_credits = rng.integers(0,12, size  = n_samples)

    num_late_payments = rng.poisson(lam = 0.8, size = n_samples).clip(0,15)

    loan_amount = rng.lognormal(mean = 9.8, sigma = 0.55, size  = n_samples).clip(1_000, 150_000)

    loan_term_months = rng.choice([12,24,36,48,60], size = n_samples)

    num_dependents = rng.integers(0,5, size = n_samples)


    risk = (
        1.8 * debt_ratio
        + 0.35*num_late_payments
        + 0.000015 * loan_amount
        - 0.000012 * income
        - 0.04 * employment_years
        - 0.002 * credit_history_months
        + 0.08 * num_dependents
        + 0.03 * (loan_term_months/12.0)
        + rng.normal(0,0.35, size = n_samples)
    )

    threshold = np.quantile(risk, 1.0 - default_rate)
    default = (risk >= threshold).astype(int)

    df = pd.DataFrame(
        {
            "age": age.astype(float),
            "income":income.astype(float),
            "employment_years":employment_years.astype(float),
            "debt_ratio": debt_ratio.astype(float),
            "credit_history_months":credit_history_months.astype(float),
            "num_pen_credits":num_pen_credits.astype(float),
            "num_late_payments": num_late_payments.astype(float),
            "loan_amount":loan_amount.astype(float),
            "loan_term_months":loan_term_months.astype(float),
            "num_dependents": num_dependents.astype(float),
            TARGET_COLUMN: default,

        }
    )
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


