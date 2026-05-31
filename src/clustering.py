import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

FACT_BALL_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\warehouse\fact_ball.csv'
PLOTS_DIR = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\plots'
os.makedirs(PLOTS_DIR, exist_ok=True)

def perform_clustering():
    print("Loading data for clustering...")
    df_ball = pd.read_csv(FACT_BALL_PATH)
    
    # 1. Aggregate Player Statistics
    print("Aggregating Batter Statistics...")
    # Calculate Total Runs and Balls Faced per batter
    batter_stats = df_ball.groupby('batter').agg(
        total_runs=('runs_batter', 'sum'),
        balls_faced=('ball', 'count'),
        times_dismissed=('is_wicket', 'sum') # Approximation of dismissals
    ).reset_index()

    # Filter out batters who haven't faced many balls to avoid skewed data (e.g., 1 ball faced, 6 runs = 600 SR)
    batter_stats = batter_stats[batter_stats['balls_faced'] > 100]

    # Calculate Derived Metrics
    batter_stats['strike_rate'] = (batter_stats['total_runs'] / batter_stats['balls_faced']) * 100
    
    # Avoid division by zero for players who have never been dismissed
    batter_stats['times_dismissed'] = batter_stats['times_dismissed'].replace(0, 1)
    batter_stats['average'] = batter_stats['total_runs'] / batter_stats['times_dismissed']

    # Select features for clustering
    features = ['average', 'strike_rate']
    X = batter_stats[features]

    # 2. Normalize Data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Apply K-Means Clustering
    # We will choose 4 clusters (e.g., Anchors, Power Hitters, Tailenders, Consistent Performers)
    print("Applying K-Means Clustering...")
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    batter_stats['Cluster'] = kmeans.fit_predict(X_scaled)

    # 4. Visualize Clusters
    print("Generating Scatter Plot...")
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x='average', y='strike_rate', hue='Cluster', 
        palette='viridis', data=batter_stats, s=100, alpha=0.7
    )
    
    # Annotate some top players to see where they fall
    top_players = batter_stats.sort_values(by='total_runs', ascending=False).head(10)
    for i, row in top_players.iterrows():
        plt.text(row['average'] + 0.5, row['strike_rate'], row['batter'], fontsize=9)

    plt.title("Batter Clustering (Average vs Strike Rate)")
    plt.xlabel("Batting Average")
    plt.ylabel("Strike Rate")
    
    plot_path = os.path.join(PLOTS_DIR, 'batter_clusters.png')
    plt.savefig(plot_path)
    plt.close()
    
    print(f"Clustering complete. Plot saved to {plot_path}")
    print("\nCluster Means:")
    print(batter_stats.groupby('Cluster')[['average', 'strike_rate']].mean())

if __name__ == "__main__":
    perform_clustering()
