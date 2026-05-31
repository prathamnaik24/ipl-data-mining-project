import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
import os

FACT_BALL_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\warehouse\fact_ball.csv'
ML_FEATURES_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\ml_features.csv'
PLOTS_DIR = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\plots'
REPORTS_DIR = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\reports'
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

def perform_outlier_analysis():
    print("Loading data for Outlier Analysis...")
    fact_ball = pd.read_csv(FACT_BALL_PATH)
    ml_features = pd.read_csv(ML_FEATURES_PATH)

    # 1. IQR Method on Match Totals
    print("Calculating Match Totals...")
    match_totals = fact_ball.groupby('match_id')['runs_total'].sum().reset_index()
    
    # Calculate IQR
    Q1 = match_totals['runs_total'].quantile(0.25)
    Q3 = match_totals['runs_total'].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    print(f"Normal Scoring Range: {lower_bound:.1f} to {upper_bound:.1f}")
    
    # Generate Boxplot
    plt.figure(figsize=(8, 6))
    sns.boxplot(y=match_totals['runs_total'], color='lightblue')
    plt.title("Distribution of Match Totals (Outlier Detection)")
    plt.ylabel("Total Runs Scored (Both Teams Combined)")
    plt.axhline(y=upper_bound, color='r', linestyle='--', label='Upper Bound (Outliers)')
    plt.axhline(y=lower_bound, color='r', linestyle='--', label='Lower Bound (Outliers)')
    plt.legend()
    plot_path = os.path.join(PLOTS_DIR, 'match_outliers_boxplot.png')
    plt.savefig(plot_path)
    plt.close()
    
    # Identify specific outlier matches
    high_outliers = match_totals[match_totals['runs_total'] > upper_bound]
    low_outliers = match_totals[match_totals['runs_total'] < lower_bound]
    
    print(f"\nFound {len(high_outliers)} unusually high-scoring matches.")
    print(f"Found {len(low_outliers)} unusually low-scoring matches.")

    # 2. Advanced Anomaly Detection (Isolation Forest)
    print("\nRunning Isolation Forest Anomaly Detection...")
    features = ['powerplay_runs', 'death_overs_runs', 'total_wickets_lost']
    X = ml_features[features]
    
    # Train Isolation Forest
    iso_forest = IsolationForest(contamination=0.05, random_state=42) # Expect ~5% anomalies
    ml_features['anomaly_score'] = iso_forest.fit_predict(X)
    
    # Extract anomalies (-1 means anomaly, 1 means normal)
    anomalies = ml_features[ml_features['anomaly_score'] == -1]
    
    # Save Report
    report_path = os.path.join(REPORTS_DIR, 'anomalous_matches.csv')
    anomalies.to_csv(report_path, index=False)
    
    print(f"Found {len(anomalies)} mathematically anomalous matches based on match trajectory.")
    print(f"Analysis Complete! Outlier plot saved to {plot_path}")
    print(f"Anomaly Report saved to {report_path}")

if __name__ == "__main__":
    perform_outlier_analysis()
