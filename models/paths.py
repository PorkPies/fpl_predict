from __future__ import annotations
import os
from dataclasses import dataclass

@dataclass
class Paths:
    data_root: str
    season: str

    @property
    def season_root(self) -> str:
        return os.path.join(self.data_root, self.season)

    @property
    def by_gw_root(self) -> str:
        return os.path.join(self.season_root, "By Gameweek")

    @property
    def master_players(self) -> str:
        return os.path.join(self.season_root, "players.csv")

    @property
    def master_teams(self) -> str:
        return os.path.join(self.season_root, "teams.csv")