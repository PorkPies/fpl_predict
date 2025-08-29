from __future__ import annotations
import argparse, os
import pandas as pd
from joblib import load
from models import Paths, build_training_frame, build_fixture_features, FPLPointsModel, aggregate_fixture_predictions


def main():
    ap = argparse.ArgumentParser(description="Predict GW player points")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--season", default="2025-2026")
    ap.add_argument("--gw", type=int, required=True)
    ap.add_argument("--model-path", default="./models/fpl_models.joblib")
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    paths = Paths(args.data_root, args.season)

    model = FPLPointsModel()
    if os.path.exists(args.model_path):
        obj = load(args.model_path)
        model.models = obj.get("models", {})
        model.feature_cols = obj.get("features", [])
    else:
        feat_train = build_training_frame(paths)
        model.fit(feat_train)

    feat_gw, players, teams = build_fixture_features(paths, args.gw)

    needed_cols = set(model.feature_cols + [
        "player_id", "match_id", "gameweek", "position", "team_id", "opponent_team_id", "is_home",
        "elo_diff", "team_elo", "opp_elo"
    ])
    for c in (needed_cols - set(feat_gw.columns)):
        feat_gw[c] = 0.0
    feat_for_pred = feat_gw[[
        "player_id", "match_id", "gameweek", "position", "team_id", "opponent_team_id", "is_home",
        "elo_diff", "team_elo", "opp_elo"
    ] + model.feature_cols]

    preds = model.predict_points(feat_for_pred)
    out = feat_gw[["player_id", "position", "team_id", "now_cost"]].copy()
    out["predicted_points"] = preds
    out = aggregate_fixture_predictions(out)

    name_map = players.set_index("player_id").get("web_name", pd.Series(index=[]))
    team_name_map = teams.set_index("id").get("short_name", pd.Series(index=[]))
    out["name"] = out["player_id"].map(name_map)
    out["team"] = out["team_id"].map(team_name_map)
    out = out.sort_values("predicted_points", ascending=False).reset_index(drop=True)

    if args.out.endswith(".csv"):
        out.to_csv(args.out, index=False)
    else:
        out.to_json(args.out, orient="records")
    print(f"Wrote {len(out)} rows to {args.out}")

if __name__ == "__main__":
    main()