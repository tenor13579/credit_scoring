from __future__ import annotations
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose  import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.generate_synthetic import FEATURE_COLUMNS

def build_preprocessor(feature_columns: Optional[List[str]] = None,) -> ColumnTransformer:
    cols = FEATURE_COLUMNS
    numeric_pipeline = Pipeline(steps = [
        ("imputer", SimpleImputer(strategy = "median"))
        ("scaler", StandardScaler())
    ])

    return ColumnTransformer(
        transformers = [("num", numeric_pipeline, cols)],
        remainder = "drop"
    )


def validate_feature_frame(df: pd.DataFrame, feature_columns: Optional[List[str]] = None) -> pd.DataFrame:
    cols = FEATURE_COLUMNS
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes: {missing}")
    out = df[cols].copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors = "coerce")
    if out.isna().any().any():
        out = out.fillna(out.median(numeric_only = True))


def to_model_matrix(preprocessor: ColumnTransformer, X: pd.DataFrame, fit: bool = False,) -> Tuple[np.ndarray, ColumnTransformer]:
    if fit:
        Xt = preprocessor.fit_transform(X)
    else:
        Xt = preprocessor.transform(X)
    return Xt, preprocessor