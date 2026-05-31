import pandas as pd
import os

# Set paths
DATA_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\raw\IPL.csv'
PROCESSED_DATA_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\matches.csv'
os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)

def load_and_preprocess_data(filepath):
    print("Loading raw data...")
    df = pd.read_csv(filepath, low_memory=False)
    
    # Create Match-Level Dataset
    match_cols = ['match_id', 'date', 'venue', 'batting_team', 'bowling_team', 
                  'toss_winner', 'toss_decision', 'match_won_by', 'city']
    
    # Drop duplicates to get one row per match
    df_matches = df[match_cols].drop_duplicates().reset_index(drop=True)
    
    # Drop matches with no result
    df_matches = df_matches.dropna(subset=['match_won_by'])
    
    print(f"Processed {len(df_matches)} matches.")
    return df, df_matches

if __name__ == "__main__":
    df_ball, df_match = load_and_preprocess_data(DATA_PATH)
    df_match.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Match-level data saved to {PROCESSED_DATA_PATH}")
