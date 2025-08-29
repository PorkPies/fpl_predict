import os
import pandas as pd
import numpy as np

# Directory to store the test data
DATA_DIR = "./data/test_data"

def create_player_stats_data():
    """Generate synthetic player stats data."""
    data = {
        "player_id": np.arange(1, 101),
        "player_name": [f"Player {i}" for i in range(1, 101)],
        "team": [f"Team {i % 20 + 1}" for i in range(100)],
        "position": np.random.choice(["Goalkeeper", "Defender", "Midfielder", "Forward"], size=100),
        "points": np.random.randint(0, 20, size=100),
        "cost": np.random.uniform(4.0, 12.0, size=100).round(1),
    }
    df = pd.DataFrame(data)
    df.to_csv(os.path.join(DATA_DIR, "player_stats.csv"), index=False)

def create_match_results_data():
    """Generate synthetic match results data."""
    data = {
        "match_id": np.arange(1, 101),
        "home_team": [f"Team {i % 20 + 1}" for i in range(100)],
        "away_team": [f"Team {(i + 1) % 20 + 1}" for i in range(100)],
        "home_score": np.random.randint(0, 5, size=100),
        "away_score": np.random.randint(0, 5, size=100),
        "date": pd.date_range(start="2023-01-01", periods=100).strftime("%Y-%m-%d"),
    }
    df = pd.DataFrame(data)
    df.to_csv(os.path.join(DATA_DIR, "match_results.csv"), index=False)

def create_team_stats_data():
    """Generate synthetic team stats data."""
    data = {
        "team_id": np.arange(1, 21),
        "team_name": [f"Team {i}" for i in range(1, 21)],
        "matches_played": np.random.randint(10, 30, size=20),
        "wins": np.random.randint(0, 20, size=20),
        "losses": np.random.randint(0, 20, size=20),
        "draws": np.random.randint(0, 10, size=20),
        "points": np.random.randint(10, 60, size=20),
    }
    df = pd.DataFrame(data)
    df.to_csv(os.path.join(DATA_DIR, "team_stats.csv"), index=False)

def main():
    """Main function to generate and store all test datasets."""
    # Ensure the data directory exists
    os.makedirs(DATA_DIR, exist_ok=True)

    # Generate and save datasets
    create_player_stats_data()
    create_match_results_data()
    create_team_stats_data()
    print(f"Test data has been generated and stored in '{DATA_DIR}'.")

if __name__ == "__main__":
    main()