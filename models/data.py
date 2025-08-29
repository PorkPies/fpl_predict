from __future__ import annotations
import os, glob
import pandas as pd

def safely_read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def load_master_tables(paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    players = pd.read_csv(paths.master_players)
    teams = pd.read_csv(paths.master_teams)
    rename = {}
    if "id" in players.columns and "player_id" not in players.columns:
        rename["id"] = "player_id"
    if "team" in players.columns and "team_id" not in players.columns:
        rename["team"] = "team_id"
    if rename:
        players = players.rename(columns=rename)
    return players, teams


def load_by_gameweek(paths):
    matches_list, fixtures_list, pms_list, pstats_list = [], [], [], []
    for gw_dir in sorted(glob.glob(os.path.join(paths.by_gw_root, "GW*"))):
        matches_list.append(safely_read_csv(os.path.join(gw_dir, "matches.csv")))
        fixtures_list.append(safely_read_csv(os.path.join(gw_dir, "fixtures.csv")))
        pms_list.append(safely_read_csv(os.path.join(gw_dir, "playermatchstats.csv")))
        pstats_list.append(safely_read_csv(os.path.join(gw_dir, "playerstats.csv")))
    matches = pd.concat([df for df in matches_list if not df.empty], ignore_index=True) if matches_list else pd.DataFrame()
    fixtures = pd.concat([df for df in fixtures_list if not df.empty], ignore_index=True) if fixtures_list else pd.DataFrame()
    pms = pd.concat([df for df in pms_list if not df.empty], ignore_index=True) if pms_list else pd.DataFrame()
    pstats = pd.concat([df for df in pstats_list if not df.empty], ignore_index=True) if pstats_list else pd.DataFrame()
    return matches, fixtures, pms, pstats
