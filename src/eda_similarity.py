import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
import os

# Set Paths
ML_FEATURES_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\ml_features.csv'
DIM_TEAM_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\warehouse\dim_team.csv'
PLOTS_DIR = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\plots'
REPORTS_DIR = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\reports'
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

def run_eda_and_similarity():
    print("Loading data...")
    df = pd.read_csv(ML_FEATURES_PATH)
    dim_team = pd.read_csv(DIM_TEAM_PATH)
    
    # Merge team names for interpretability
    df = df.merge(dim_team, left_on='batting_team_id', right_on='team_id', how='left').rename(columns={'team_name': 'batting_team'})
    df = df.merge(dim_team, left_on='match_won_by_id', right_on='team_id', how='left').rename(columns={'team_name': 'match_won_by'})

    print("Generating EDA Visualizations...")
    
    # 1. Toss Impact Analysis
    plt.figure(figsize=(6, 4))
    sns.countplot(x='toss_winner_is_match_winner', data=df)
    plt.title("Did the Toss Winner also win the Match?")
    plt.xticks([0, 1], ['No', 'Yes'])
    plt.savefig(os.path.join(PLOTS_DIR, 'toss_impact.png'))
    plt.close()

    # 2. Powerplay Runs vs. Match Outcome
    # We will see if the batting team scored more powerplay runs when they won the match
    df['batting_team_won'] = (df['batting_team_id'] == df['match_won_by_id']).astype(int)
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='batting_team_won', y='powerplay_runs', data=df)
    plt.title("Powerplay Runs Scored: Match Won vs. Match Lost")
    plt.xticks([0, 1], ['Match Lost', 'Match Won'])
    plt.savefig(os.path.join(PLOTS_DIR, 'powerplay_impact.png'))
    plt.close()

    print("Calculating Team Similarity (Cosine Similarity)...")
    
    # Calculate average stats per team
    team_stats = df.groupby('batting_team')[['powerplay_runs', 'death_overs_runs', 'total_wickets_lost']].mean()
    
    # Calculate Cosine Similarity
    sim_matrix = cosine_similarity(team_stats)
    sim_df = pd.DataFrame(sim_matrix, index=team_stats.index, columns=team_stats.index)
    
    # 3. Similarity Heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(sim_df, annot=False, cmap='coolwarm', cbar=True)
    plt.title("IPL Team Playing Style Similarity")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'team_similarity_heatmap.png'))
    plt.close()
    
    # 4. Generate Top Similarities Report
    # Unstack the matrix, remove self-similarity (1.0), and sort
    sim_df.index.name = None
    sim_df.columns.name = None
    sim_unstacked = sim_df.unstack().reset_index()
    sim_unstacked.columns = ['Team A', 'Team B', 'Similarity Score']
    sim_unstacked = sim_unstacked[sim_unstacked['Team A'] != sim_unstacked['Team B']]
    
    # Drop duplicates (A-B and B-A) by sorting team names
    sim_unstacked['sorted_pair'] = sim_unstacked.apply(lambda row: tuple(sorted([row['Team A'], row['Team B']])), axis=1)
    top_similarities = sim_unstacked.drop_duplicates(subset=['sorted_pair']).drop(columns=['sorted_pair'])
    top_similarities = top_similarities.sort_values(by='Similarity Score', ascending=False)
    
    report_path = os.path.join(REPORTS_DIR, 'top_team_similarities.csv')
    top_similarities.to_csv(report_path, index=False)
    
    print(f"Analysis Complete!")
    print(f"Plots saved to: {PLOTS_DIR}")
    print(f"Similarity Report saved to: {report_path}")

if __name__ == "__main__":
    run_eda_and_similarity()
