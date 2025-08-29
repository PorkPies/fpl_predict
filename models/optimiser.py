from __future__ import annotations
from typing import Dict, List
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

POSITION_NAMES = ["GKP", "DEF", "MID", "FWD"]


def optimize_actions(
    gw_pred: pd.DataFrame,
    squad_df: pd.DataFrame,
    bank: float,
    free_transfers: int = 1,
    max_transfers: int = 2,
    consider_pool_size_per_pos: int = 40,
    bench_boost: bool = False,
) -> Dict:
    pool = gw_pred.copy()
    pool_price = pool[["player_id", "now_cost"]].drop_duplicates().set_index("player_id")["now_cost"].to_dict()
    pool_pos = gw_pred[["player_id", "position", "team_id"]].drop_duplicates().set_index("player_id")

    top_pool_ids = []
    for pos in POSITION_NAMES:
        pos_df = gw_pred[gw_pred["position"] == pos]
        top_pool_ids += pos_df.sort_values("predicted_points", ascending=False).head(consider_pool_size_per_pos)["player_id"].tolist()
    top_pool_ids = set(top_pool_ids).union(set(squad_df["player_id"].tolist()))
    pool = gw_pred[gw_pred["player_id"].isin(top_pool_ids)].copy()

    ids = sorted(pool["player_id"].unique().tolist())
    id_index = {pid: i for i, pid in enumerate(ids)}

    pred_points = pool.groupby("player_id")["predicted_points"].sum().reindex(ids).fillna(0.0).values

    pos_of = pool_pos.reindex(ids)["position"].tolist()
    club_of = pool_pos.reindex(ids)["team_id"].fillna(-1).astype(int).tolist()
    price_of = np.array([pool_price.get(pid, 0.0) for pid in ids])

    current_ids = squad_df["player_id"].tolist()
    current_idx = set(id_index[pid] for pid in current_ids if pid in id_index)
    sell_price_map = {int(r.player_id): float(r.sell_price) for r in squad_df.itertuples(index=False)}
    sell_prices = np.array([sell_price_map.get(pid, pool_price.get(pid, 0.0)) for pid in ids])

    model = cp_model.CpModel()
    in_squad = [model.NewBoolVar(f"in_{i}") for i in range(len(ids))]
    in_start = [model.NewBoolVar(f"start_{i}") for i in range(len(ids))]
    is_captain = [model.NewBoolVar(f"cap_{i}") for i in range(len(ids))]

    def pos_mask(target: str) -> List[int]:
        return [1 if p == target else 0 for p in pos_of]

    model.Add(sum(in_squad) == 15)
    model.Add(sum(in_squad[i] * pos_mask("GKP")[i] for i in range(len(ids))) == 2)
    model.Add(sum(in_squad[i] * pos_mask("DEF")[i] for i in range(len(ids))) == 5)
    model.Add(sum(in_squad[i] * pos_mask("MID")[i] for i in range(len(ids))) == 5)
    model.Add(sum(in_squad[i] * pos_mask("FWD")[i] for i in range(len(ids))) == 3)

    clubs = sorted(set(club_of) - {-1})
    for club in clubs:
        idxs = [i for i, c in enumerate(club_of) if c == club]
        if idxs:
            model.Add(sum(in_squad[i] for i in idxs) <= 3)

    model.Add(sum(in_start) == 11)
    for i in range(len(ids)):
        model.Add(in_start[i] <= in_squad[i])
    model.Add(sum(in_start[i] * pos_mask("GKP")[i] for i in range(len(ids))) == 1)
    model.Add(sum(in_start[i] * pos_mask("DEF")[i] for i in range(len(ids))) >= 3)
    model.Add(sum(in_start[i] * pos_mask("MID")[i] for i in range(len(ids))) >= 2)
    model.Add(sum(in_start[i] * pos_mask("FWD")[i] for i in range(len(ids))) >= 1)

    model.Add(sum(is_captain) == 1)
    for i in range(len(ids)):
        model.Add(is_captain[i] <= in_start[i])

    was_current = [1 if i in current_idx else 0 for i in range(len(ids))]
    out_flags, in_flags = [], []
    for i in range(len(ids)):
        out_i = model.NewBoolVar(f"out_{i}")
        in_i = model.NewBoolVar(f"innew_{i}")
        model.Add(out_i >= was_current[i] - in_squad[i])
        model.Add(out_i <= was_current[i])
        model.Add(out_i <= 1 - in_squad[i])
        model.Add(in_i >= in_squad[i] - was_current[i])
        model.Add(in_i <= in_squad[i])
        model.Add(in_i <= 1 - was_current[i])
        out_flags.append(out_i)
        in_flags.append(in_i)
    num_transfers = model.NewIntVar(0, 15, "num_transfers")
    model.Add(num_transfers == sum(out_flags))
    model.Add(num_transfers == sum(in_flags))
    model.Add(num_transfers <= max_transfers)

    current_sell_value = sum(sell_prices[i] for i in range(len(ids)) if was_current[i] == 1)
    new_cost_terms = []
    for i in range(len(ids)):
        price_now = int(round(price_of[i] * 10))
        sell_now = int(round(sell_prices[i] * 10))
        term = model.NewIntVar(0, 2000, f"cost_{i}")
        keep_i = model.NewBoolVar(f"keep_{i}")
        model.Add(keep_i <= in_squad[i])
        model.Add(keep_i <= was_current[i])
        model.Add(keep_i >= in_squad[i] + was_current[i] - 1)
        add_i = model.NewBoolVar(f"add_{i}")
        model.Add(add_i <= in_squad[i])
        model.Add(add_i <= 1 - was_current[i])
        model.Add(add_i >= in_squad[i] - was_current[i])
        ki = model.NewIntVar(0, 2000, f"kival_{i}")
        ai = model.NewIntVar(0, 2000, f"aival_{i}")
        model.AddMultiplicationEquality(ki, [keep_i, sell_now])
        model.AddMultiplicationEquality(ai, [add_i, price_now])
        model.Add(term == ki + ai)
        new_cost_terms.append(term)
    new_cost_total = model.NewIntVar(0, 30000, "new_cost_total")
    model.Add(new_cost_total == sum(new_cost_terms))
    budget_total = int(round((current_sell_value + bank) * 10))
    model.Add(new_cost_total <= budget_total)

    scale = 1000
    point_ints = [int(round(p * scale)) for p in pred_points]

    start_points_terms, cap_points_terms = [], []
    for i in range(len(ids)):
        sp = model.NewIntVar(0, 2000000, f"sp_{i}")
        cp = model.NewIntVar(0, 2000000, f"cp_{i}")
        model.AddMultiplicationEquality(sp, [in_start[i], point_ints[i]])
        model.AddMultiplicationEquality(cp, [is_captain[i], point_ints[i]])
        start_points_terms.append(sp)
        cap_points_terms.append(cp)

    extra_transfers = model.NewIntVar(0, 15, "extra_transfers")
    model.Add(extra_transfers >= 0)
    model.Add(extra_transfers >= num_transfers - free_transfers)

    hit_penalty = 4 * 1000
    hit_terms = model.NewIntVar(0, 1000 * 100, "hit_terms")
    model.AddMultiplicationEquality(hit_terms, [extra_transfers, hit_penalty])

    model.Maximize(sum(start_points_terms) + sum(cap_points_terms) - hit_terms)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 15.0
    solver.parameters.num_search_workers = 4
    res = solver.Solve(model)

    if res not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("Optimizer could not find a plan under constraints")

    picks, starters, captain = [], [], None
    for i, pid in enumerate(ids):
        if solver.Value(in_squad[i]) == 1:
            picks.append(pid)
        if solver.Value(in_start[i]) == 1:
            starters.append(pid)
        if solver.Value(is_captain[i]) == 1:
            captain = pid

    transfers_out = [ids[i] for i in range(len(ids)) if was_current[i] == 1 and solver.Value(in_squad[i]) == 0]
    transfers_in = [ids[i] for i in range(len(ids)) if was_current[i] == 0 and solver.Value(in_squad[i]) == 1]

    start_points = sum(point_ints[i] / scale for i in range(len(ids)) if solver.Value(in_start[i]) == 1)
    cap_points = sum(point_ints[i] / scale for i in range(len(ids)) if solver.Value(is_captain[i]) == 1)
    hits = (4) * max(0, solver.Value(num_transfers) - free_transfers)

    return {
        "status": str(res),
        "num_transfers": int(solver.Value(num_transfers)),
        "extra_transfers": max(0, int(solver.Value(num_transfers) - free_transfers)),
        "transfer_hit_points": float(hits),
        "transfers_out": transfers_out,
        "transfers_in": transfers_in,
        "squad_after": picks,
        "starters": starters,
        "captain": captain,
        "expected_points_start": float(start_points + cap_points),
    }
