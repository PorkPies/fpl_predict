from __future__ import annotations
import os, glob
import pandas as pd
from pathlib import Path
from .paths import Paths

POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def safely_read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _position_lookup_from_playerstats(season_root: str) -> pd.DataFrame:
    ps_path = os.path.join(season_root, "playerstats.csv")
    ps = safely_read_csv(ps_path)
    if ps.empty:
        return pd.DataFrame(columns=["player_id", "element_type", "position"])
    pid_col = "id" if "id" in ps.columns else ("player_id" if "player_id" in ps.columns else None)
    if pid_col is None:
        return pd.DataFrame(columns=["player_id", "element_type", "position"])
    out = ps[[pid_col]].drop_duplicates().rename(columns={pid_col: "player_id"})
    if "element_type" in ps.columns:
        et = ps[[pid_col, "element_type"]].drop_duplicates().rename(columns={pid_col: "player_id"})
        out = out.merge(et, on="player_id", how="left")
        out["position"] = out["element_type"].map(POS_MAP)
    else:
        pos_col = None
        for c in ("position", "pos", "singular_name_short", "singular_name"):
            if c in ps.columns:
                pos_col = c
                break
        if pos_col:
            tmp = ps[[pid_col, pos_col]].drop_duplicates().rename(columns={pid_col: "player_id", pos_col: "position"})
            out = out.merge(tmp, on="player_id", how="left")
            inv = {v: k for k, v in POS_MAP.items()}
            out["element_type"] = out["position"].map(inv)
        else:
            out["element_type"] = pd.NA
            out["position"] = pd.NA
    return out


def _position_lookup_from_pgws(season_root: str) -> pd.DataFrame:
    base = os.path.join(season_root, "By Gameweek")
    gw_dirs = sorted(glob.glob(os.path.join(base, "GW*")))
    for gw in gw_dirs:
        for fname in ("playerstats.csv", "players.csv"):
            p = os.path.join(gw, fname)
            df = safely_read_csv(p)
            if df.empty:
                continue
            pid_col = "id" if "id" in df.columns else ("player_id" if "player_id" in df.columns else None)
            if pid_col is None:
                continue
            has_et = "element_type" in df.columns
            has_pos_str = any(c in df.columns for c in ("position", "pos", "singular_name_short", "singular_name"))
            if not has_et and not has_pos_str:
                continue
            out = df[[pid_col]].drop_duplicates().rename(columns={pid_col: "player_id"})
            if has_et:
                et = df[[pid_col, "element_type"]].drop_duplicates().rename(columns={pid_col: "player_id"})
                out = out.merge(et, on="player_id", how="left")
                out["position"] = out["element_type"].map(POS_MAP)
            else:
                pos_col = next(c for c in ("position", "pos", "singular_name_short", "singular_name") if c in df.columns)
                tmp = df[[pid_col, pos_col]].drop_duplicates().rename(columns={pid_col: "player_id", pos_col: "position"})
                out = out.merge(tmp, on="player_id", how="left")
                inv = {v: k for k, v in POS_MAP.items()}
                out["element_type"] = out["position"].map(inv)
            return out
    return pd.DataFrame(columns=["player_id", "element_type", "position"])


def _position_lookup_from_pgw_master(season_root: str) -> pd.DataFrame:
    p = os.path.join(season_root, "player_gameweek_stats.csv")
    df = safely_read_csv(p)
    if df.empty:
        return pd.DataFrame(columns=["player_id", "element_type", "position"])
    pid_col = "id" if "id" in df.columns else ("player_id" if "player_id" in df.columns else None)
    if pid_col is None:
        return pd.DataFrame(columns=["player_id", "element_type", "position"])
    out = df[[pid_col]].drop_duplicates().rename(columns={pid_col: "player_id"})
    if "element_type" in df.columns:
        et = df[[pid_col, "element_type"]].drop_duplicates().rename(columns={pid_col: "player_id"})
        out = out.merge(et, on="player_id", how="left")
        out["position"] = out["element_type"].map(POS_MAP)
    else:
        pos_col = None
        for c in ("position", "pos", "singular_name_short", "singular_name"):
            if c in df.columns:
                pos_col = c
                break
        if pos_col:
            tmp = df[[pid_col, pos_col]].drop_duplicates().rename(columns={pid_col: "player_id", pos_col: "position"})
            out = out.merge(tmp, on="player_id", how="left")
            inv = {v: k for k, v in POS_MAP.items()}
            out["element_type"] = out["position"].map(inv)
        else:
            out["element_type"] = pd.NA
            out["position"] = pd.NA
    return out


def build_position_lookup(season_root: str) -> pd.DataFrame:
    # 1) season-root playerstats
    pos = _position_lookup_from_playerstats(season_root)
    if not pos.empty and (pos["element_type"].notna().any() or pos["position"].notna().any()):
        return pos
    # 2) player_gameweek_stats (newer seasons)
    pos = _position_lookup_from_pgw_master(season_root)
    if not pos.empty and (pos["element_type"].notna().any() or pos["position"].notna().any()):
        return pos
    # 3) scan GW folders
    pos = _position_lookup_from_pgws(season_root)
    if not pos.empty and (pos["element_type"].notna().any() or pos["position"].notna().any()):
        return pos
    # 4) last-ditch: season-root players.csv with string position labels
    p = os.path.join(season_root, "players.csv")
    df = safely_read_csv(p)
    if not df.empty:
        pid_col = "id" if "id" in df.columns else ("player_id" if "player_id" in df.columns else None)
        if pid_col:
            out = df[[pid_col]].drop_duplicates().rename(columns={pid_col: "player_id"})
            pos_col = None
            for c in ("position", "pos", "singular_name_short", "singular_name"):
                if c in df.columns:
                    pos_col = c
                    break
            if pos_col:
                tmp = df[[pid_col, pos_col]].drop_duplicates().rename(columns={pid_col: "player_id", pos_col: "position"})
                out = out.merge(tmp, on="player_id", how="left")
                inv = {v: k for k, v in POS_MAP.items()}
                out["element_type"] = out["position"].map(inv)
                return out
    return pd.DataFrame(columns=["player_id", "element_type", "position"])


def load_master_tables(paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    players = safely_read_csv(paths.master_players)
    teams = safely_read_csv(paths.master_teams)

    # Normalize id/team columns if present under alternate names
    rename = {}
    if "id" in players.columns and "player_id" not in players.columns:
        rename["id"] = "player_id"
    if "team" in players.columns and "team_id" not in players.columns:
        rename["team"] = "team_id"
    if "team_code" in players.columns and "team_id" not in players.columns:
        rename["team_code"] = "team_id"
    if rename:
        players = players.rename(columns=rename)

    # Ensure team_id exists (needed to determine home/away via matches)
    if "team_id" not in players.columns:
        raise RuntimeError(
            "Season-root players.csv must have a team column ('team' or 'team_id'). "
            "The loader renames 'team' -> 'team_id'; if neither exists, we cannot derive sides."
        )

    # Attach robust position mapping (handles seasons where GW files lack element_type)
    pos_map = build_position_lookup(paths.season_root)
    if not pos_map.empty:
        players = players.merge(pos_map, on="player_id", how="left")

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



if __name__ == "__main__":
    data_root = Path("/home/samalbutler/FPL/fpl_predict/data")
    season = "2025-2026"
    paths = Paths(data_root=data_root, season=season)
    if not paths.data_root.exists():
        raise FileNotFoundError(f"Data root path '{paths.data_root}' does not exist.")
    players, teams = load_master_tables(paths)
    matches, fixtures, pms, pstats = load_by_gameweek(paths)
    print(f"Loaded {len(players)} players and {len(teams)} teams")
    print(f"Loaded {len(matches)} matches, {len(fixtures)} fixtures, {len(pms)} playermatchstats, {len(pstats)} playerstats")