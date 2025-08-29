from __future__ import annotations
import argparse, os, json
import pandas as pd
from joblib import load
from models import Paths, build_training_frame, build_fixture_features, FPLPointsModel, aggregate_fixture_predictions
from models.optimiser import optimize_actions


def main():
    ap = argparse.ArgumentParser(description="Optimize transfers + XI + captain")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--season", default="2025-2026")
    ap.add_argument("--gw", type=int, required=True)
    ap.add_argument("--model-path", default="./models/fpl_models.joblib")
    ap.add_argument("--predictions", default="")
    ap.add_argument("--squad", required=True)
    ap.add_argument("--bank", type=float, default=0.0)
    ap.add_argument("--free-transfers", type=int, default=1)
    ap.add_argument("--max-transfers", type=int, default=2)
    ap.add_argument("--pool-size", type=int, default=40)
    ap.add_argument("--bench-boost", action="store_true")
    ap.add_argument("--out", default="plan.json")
    args = ap.parse_args()

    paths = Paths(args.data_root, args.season)

    if args.predictions and os.path.exists(args.predictions):
        gw_pred = pd.read_csv(args.predictions) if args.predictions.endswith(".csv") else pd.read_json(args.predictions)
    else:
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
        gw_pred = feat_gw[["player_id", "position", "team_id", "now_cost"]].copy()
        gw_pred["predicted_points"] = preds
        gw_pred = aggregate_fixture_predictions(gw_pred)

    if gw_pred["now_cost"].max() > 50:
        gw_pred["now_cost"] = gw_pred["now_cost"].astype(float) / 10.0

    squad_df = pd.read_csv(args.squad)
    if squad_df["sell_price"].max() > 50:
        squad_df["sell_price"] = squad_df["sell_price"].astype(float) / 10.0

    plan = optimize_actions(
        gw_pred=gw_pred,
        squad_df=squad_df,
        bank=args.bank,
        free_transfers=args.free_transfers,
        max_transfers=args.max_transfers,
        consider_pool_size_per_pos=args.pool_size,
        bench_boost=args.bench_boost,
    )

    with open(args.out, "w") as f:
        json.dump(plan, f, indent=2)
    print(f"Plan saved -> {args.out}")

if __name__ == "__main__":
    main()