import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

ML_FEATURES_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\ml_features.csv'
MODEL_SAVE_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\models\best_classification_model.pkl'
PLOTS_DIR = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\plots'

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

def build_advanced_classification_models():
    print("Loading engineered ML features...")
    df = pd.read_csv(ML_FEATURES_PATH)
    
    # Target and Features
    target = 'match_won_by_id'
    # Base features + Engineered features
    features = ['venue_id', 'batting_team_id', 'bowling_team_id', 
                'toss_winner_is_match_winner', 'powerplay_runs', 
                'death_overs_runs', 'total_wickets_lost']
    
    df_model = df[features + [target]].dropna()
    X = df_model[features]
    y = df_model[target]
    
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\nTraining Random Forest Classifier...")
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_train, y_train)
    rf_pred = rf_clf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    print(f"Random Forest Accuracy: {rf_acc:.4f}")

    print("\nTraining Gradient Boosting Classifier...")
    gb_clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_clf.fit(X_train, y_train)
    gb_pred = gb_clf.predict(X_test)
    gb_acc = accuracy_score(y_test, gb_pred)
    print(f"Gradient Boosting Accuracy: {gb_acc:.4f}")

    # Select best model
    best_clf = gb_clf if gb_acc > rf_acc else rf_clf
    best_pred = gb_pred if gb_acc > rf_acc else rf_pred
    best_name = "Gradient Boosting" if gb_acc > rf_acc else "Random Forest"
    
    print(f"\nBest Model: {best_name}")
    print("Classification Report:")
    print(classification_report(y_test, best_pred, zero_division=0))
    
    # Save Model
    joblib.dump(best_clf, MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")

    # Generate Confusion Matrix
    print("Generating Confusion Matrix plot...")
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap='Blues')
    plt.title(f"Confusion Matrix ({best_name})")
    plt.xlabel('Predicted Team ID')
    plt.ylabel('True Team ID')
    plt.tight_layout()
    cm_path = os.path.join(PLOTS_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion Matrix saved to {cm_path}")

if __name__ == "__main__":
    if os.path.exists(ML_FEATURES_PATH):
        build_advanced_classification_models()
    else:
        print(f"Error: {ML_FEATURES_PATH} not found. Please run feature engineering first.")
