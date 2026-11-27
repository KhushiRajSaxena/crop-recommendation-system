"""Data cleaning and model training for the crop recommender."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

DATA = Path(__file__).resolve().parent / "data" / "crop_data.csv"

SOIL = ["Ph", "K", "P", "N", "Zn", "S"]
SEASONS = {"W": "Winter", "Sp": "Spring", "Su": "Summer", "Au": "Autumn"}
COLORS = ["black", "brown", "dark brown", "reddish brown", "red", "gray", "yellowish brown", "other"]


def clean_color(raw: str) -> str:
    """Collapse the ~45 spellings in the raw data into a few soil colours."""
    c = str(raw).lower().replace("grey", "gray").replace("redish", "reddish").replace("reddis ", "reddish ")
    if "yellow" in c:
        return "yellowish brown"
    if "red" in c and "brown" in c or c.startswith("reddish"):
        return "reddish brown"
    if "red" in c:
        return "red"
    if "black" in c:
        return "black"
    if "gray" in c:
        return "gray"
    if "dark" in c and "brown" in c or "darkbrown" in c:
        return "dark brown"
    if "brown" in c:
        return "brown"
    return "other"


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df["color"] = df["Soilcolor"].map(clean_color)
    return df


def weather_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in SOIL + ["Soilcolor", "label", "color"]]


def zones(df: pd.DataFrame) -> pd.DataFrame:
    """The dataset has a small number of distinct weather profiles (one per area).
    Return them, most common first, with a human-readable name."""
    w = weather_columns(df)
    z = df.groupby(w).size().reset_index(name="samples").sort_values("samples", ascending=False)
    z = z.reset_index(drop=True)
    z["name"] = [
        f"Zone {i + 1} · summer {r['T2M_MIN-Su']:.0f}–{r['T2M_MAX-Su']:.0f}°C · "
        f"summer rain {r['PRECTOTCORR-Su']:.1f} mm/day"
        for i, r in z.iterrows()
    ]
    return z


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[SOIL + weather_columns(df)].copy()
    for c in COLORS:
        X[f"color_{c}"] = (df["color"] == c).astype(int)
    return X


def train(df: pd.DataFrame) -> tuple[RandomForestClassifier, dict]:
    X, y = features(df), df["label"]
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    classes = np.unique(y)
    top3 = np.argsort(proba, axis=1)[:, ::-1][:, :3]
    truth = np.searchsorted(classes, y.to_numpy())
    metrics = {
        "top1": float((top3[:, 0] == truth).mean()),
        "top3": float((top3 == truth[:, None]).any(axis=1).mean()),
        "baseline": float(y.value_counts(normalize=True).max()),
        "rows": len(df),
        "crops": len(classes),
    }
    model.fit(X, y)
    return model, metrics
