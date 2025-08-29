from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

POSITION_NAMES = ["GKP", "DEF", "MID", "FWD"]
CLEAN_SHEET_POINTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}

class FPLPointsModel:
    def __init__(self):
        self.models: Dict[str, HistGradientBoostingRegressor | None] = {}
        self.feature_cols: List[str] = []

    def _make_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        all_cols = df.columns.tolist()
        feature_cols = [c for c in all_cols if c not in (
            "player_id", "match_id", "gameweek", "position", "team_id", "opponent_team_id", "target_points"
        )]
        if not self.feature_cols:
            self.feature_cols = feature_cols
        else:
            for c in self.feature_cols:
                if c not in df.columns:
                    df[c] = 0.0
            feature_cols = self.feature_cols
        X = df[feature_cols].fillna(0.0).astype(float)
        y = df["target_points"].astype(float)
        return X, y

    def fit(self, train_df: pd.DataFrame, random_state: int = 42) -> Dict[str, float]:
        metrics = {}
        for pos in POSITION_NAMES:
            d = train_df[train_df["position"] == pos].copy()
            if len(d) < 200:
                self.models[pos] = None
                continue
            X, y = self._make_features(d)
            Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, random_state=random_state)
            model = HistGradientBoostingRegressor(
                loss="squared_error", max_depth=6, max_iter=300, learning_rate=0.07,
                l2_regularization=0.0, early_stopping=True, random_state=random_state,
            )
            model.fit(Xtr, ytr)
            pred = model.predict(Xval)
            metrics[pos] = float(mean_absolute_error(yval, pred))
            self.models[pos] = model
        return metrics

    def save(self, path: str):
        dump({"models": self.models, "features": self.feature_cols}, path)

    def load(self, path: str):
        obj = load(path)
        self.models = obj.get("models", {})
        self.feature_cols = obj.get("features", [])
        return self

    def predict_points(self, features_df: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, r in features_df.iterrows():
            pos = r["position"]
            row = r.drop(labels=["player_id", "match_id", "gameweek", "position", "team_id", "opponent_team_id"], errors="ignore")
            x = row.reindex(self.feature_cols, fill_value=0.0).astype(float).values.reshape(1, -1)
            model = self.models.get(pos)
            if model is None:
                # Heuristic fallback
                base = (r.get("mins_roll3", 0) / 90.0) * (r.get("form_roll3", 0))
                off = 6 * r.get("xg_roll6", 0) + 3 * r.get("xa_roll6", 0)
                ed = max(-400.0, min(400.0, r.get("elo_diff", 0)))
                cs_prob = 1.0 / (1.0 + np.exp(-ed / 60.0))
                cs_pts = CLEAN_SHEET_POINTS.get(pos, 0) * cs_prob
                preds.append(base + off + cs_pts)
            else:
                preds.append(float(model.predict(x)[0]))
        return np.array(preds)
