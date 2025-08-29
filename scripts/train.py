from __future__ import annotations
import argparse, json, os
from joblib import dump
from models import Paths, build_training_frame, FPLPointsModel


def main():
    ap = argparse.ArgumentParser(description="Train FPL models")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--season", default="2025-2026")
    ap.add_argument("--model-path", default="./models/fpl_models.joblib")
    args = ap.parse_args()

    paths = Paths(args.data_root, args.season)
    feat = build_training_frame(paths)
    model = FPLPointsModel()
    metrics = model.fit(feat)

    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    dump({"models": model.models, "features": model.feature_cols}, args.model_path)
    print(json.dumps({"mae_by_pos": metrics, "model_path": args.model_path}, indent=2))

if __name__ == "__main__":
    main()
