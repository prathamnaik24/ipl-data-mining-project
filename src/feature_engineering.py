import pandas as pd
import os

WAREHOUSE_DIR = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\warehouse'
OUTPUT_FILE = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\ml_features.csv'

def engineer_features():
    print("Loading data from warehouse...")
    fact_match = pd.read_csv(os.path.join(WAREHOUSE_DIR, 'fact_match.csv'))
    fact_ball = pd.read_csv(os.path.join(WAREHOUSE_DIR, 'fact_ball.csv'))

    # 1. Match-Level Features
    print("Engineering Match-Level features...")
    # Does winning toss mean winning match?
    fact_match['toss_winner_is_match_winner'] = (fact_match['toss_winner_id'] == fact_match['match_won_by_id']).astype(int)

    # 2. Ball-Level Aggregations
    print("Engineering Ball-Level aggregations...")
    # Powerplay runs (Overs 0 to 5)
    powerplay_mask = fact_ball['over'] < 6
    powerplay_runs = fact_ball[powerplay_mask].groupby('match_id')['runs_total'].sum().reset_index()
    powerplay_runs.rename(columns={'runs_total': 'powerplay_runs'}, inplace=True)

    # Death overs runs (Overs 16 to 19)
    death_mask = fact_ball['over'] >= 16
    death_runs = fact_ball[death_mask].groupby('match_id')['runs_total'].sum().reset_index()
    death_runs.rename(columns={'runs_total': 'death_overs_runs'}, inplace=True)

    # Total Wickets Lost
    wickets = fact_ball.groupby('match_id')['is_wicket'].sum().reset_index()
    wickets.rename(columns={'is_wicket': 'total_wickets_lost'}, inplace=True)

    # 3. Merge Features
    print("Merging features into final ML dataset...")
    ml_df = fact_match.merge(powerplay_runs, on='match_id', how='left')
    ml_df = ml_df.merge(death_runs, on='match_id', how='left')
    ml_df = ml_df.merge(wickets, on='match_id', how='left')

    # Handle Missing Values (e.g. if no runs were scored in death overs because match ended early)
    ml_df.fillna({
        'powerplay_runs': 0,
        'death_overs_runs': 0,
        'total_wickets_lost': 0
    }, inplace=True)

    # Drop target ID if it's NaN (No result match)
    ml_df = ml_df.dropna(subset=['match_won_by_id'])

    # Save
    ml_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Feature Engineering complete! Output saved to {OUTPUT_FILE}")
    print(f"Final shape: {ml_df.shape}")
    print("\nSample Data:")
    print(ml_df.head(3))

if __name__ == "__main__":
    engineer_features()
