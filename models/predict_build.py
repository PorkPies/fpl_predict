from __future__ import annotations
import os
import numpy as np
import pandas as pd
from .paths import Paths
from .data import load_master_tables, load_by_gameweek, safely_read_csv
from .features import attach_match_side, rolling_player_features


def build_training_frame(paths: Paths) -> pd.DataFrame:
    players, _ = load_master_tables(paths)
    matches, fixtures, pms, _ = load_by_gameweek(paths)
    if pms.empty or matches.empty:
        raise RuntimeError("Could not load playermatchstats/matches from By Gameweek; check your data path.")
    print(pms.columns)
    # Ensure position exists
    if "element_type" not in players.columns and "position" not in players.columns:
        raise RuntimeError("No position info found in season data (element_type/position). Update loaders or provide a map.")
    pm = attach_match_side(pms, matches, players)
    feat = rolling_player_features(pm)
    return feat


def build_fixture_features(paths: Paths, gw: int):
    players, teams = load_master_tables(paths)
    gw_dir = os.path.join(paths.by_gw_root, f"GW{gw}")
    fixtures = safely_read_csv(os.path.join(gw_dir, "fixtures.csv"))

    matches_hist, _, pms_hist, _ = load_by_gameweek(paths)
    if pms_hist.empty or matches_hist.empty:
        raise RuntimeError("Missing history to build features.")
    pm_hist = attach_match_side(pms_hist, matches_hist, players)
    feat_hist = rolling_player_features(pm_hist)

    team_ids = pd.unique(pd.concat([fixtures["home_team"], fixtures["away_team"]], ignore_index=True)) if not fixtures.empty else np.array([])
    candidates = players[players["team_id"].isin(team_ids)].copy()
    # Use precomputed position from master tables (works even if GW snapshots lack element_type)
    if "position" not in candidates.columns:
        # try to derive from element_type if present
        if "element_type" in candidates.columns:
            candidates["position"] = candidates["element_type"].map({1:"GKP",2:"DEF",3:"MID",4:"FWD"})
        else:
            raise RuntimeError("Player positions not available in any source. Cannot build fixture candidates.")

    rows = []

    for _, fx in fixtures.iterrows():
        for team_side, opp_side, is_home in (("home_team", "away_team", 1), ("away_team", "home_team", 0)):
            if pd.isna(fx[team_side]) or pd.isna(fx[opp_side]):
                continue  # Skip rows with missing team data
            team_id = int(fx[team_side])
            opp_id = int(fx[opp_side])
            team_players = candidates[candidates["team_id"] == team_id]
            for _, p in team_players.iterrows():
                rows.append({
                    "player_id": int(p["player_id"]),
                    "position": p["position"],
                    "team_id": team_id,
                    "opponent_team_id": opp_id,
                    "is_home": is_home,
                    "match_id": fx.get("match_id", np.nan),
                    "gameweek": gw,
                    "team_elo": fx.get("home_team_elo" if is_home else "away_team_elo", np.nan),
                    "opp_elo": fx.get("away_team_elo" if is_home else "home_team_elo", np.nan),
                })

    feat_future = pd.DataFrame(rows)
    if feat_future.empty:
        raise RuntimeError(f"No fixtures found for GW{gw} at {gw_dir}")
    feat_future["elo_diff"] = feat_future["team_elo"].astype(float) - feat_future["opp_elo"].astype(float)

    last_hist = (feat_hist.sort_values(["player_id", "gameweek"]).groupby("player_id").tail(1))
    feat = feat_future.merge(last_hist.drop(columns=["match_id", "opponent_team_id", "team_id"]).add_prefix("hist_"),
                             left_on="player_id", right_on="hist_player_id", how="left")

    for c in feat.columns:
        if c.startswith("hist_"):
            feat[c] = feat[c].fillna(0.0)
    rename = {c: c.replace("hist_", "") for c in feat.columns if c.startswith("hist_")}
    feat = feat.rename(columns=rename)
    feat = feat.drop(columns=[c for c in feat.columns if c.startswith("hist_")], errors="ignore")

    keep_player_cols = ["player_id", "team_id", "now_cost", "web_name", "position", "element_type"]
    players_small = players[players.columns.intersection(keep_player_cols)].copy()
    feat = feat.merge(players_small, on="player_id", how="left")
    return feat, players, teams


def aggregate_fixture_predictions(pred_df: pd.DataFrame) -> pd.DataFrame:
    agg = (pred_df.groupby(["player_id", "position", "team_id", "now_cost"], as_index=False)
                 .agg(predicted_points=("predicted_points", "sum")))
    return agg
