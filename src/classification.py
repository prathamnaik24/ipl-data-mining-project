import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

PROCESSED_DATA_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\matches.csv'
MODEL_SAVE_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\models\rf_model.pkl'
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

def build_classification_model(filepath):
    print("Loading processed data...")
    df_matches = pd.read_csv(filepath)
    
    features = ['venue', 'batting_team', 'bowling_team', 'toss_winner', 'toss_decision']
    target = 'match_won_by'
    
    df_model = df_matches[features + [target]].dropna()
    X = df_model[features]
    y = df_model[target]
    
    # Label Encoding
    encoders = {}
    X_encoded = pd.DataFrame(index=X.index)
    for col in X.columns:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X[col])
        encoders[col] = le
    X = X_encoded
        
    y_le = LabelEncoder()
    y = y_le.fit_transform(y)
    
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model Training
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluation
    y_pred = clf.predict(X_test)
    print(f"\nModel Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    
    # Save Model
    joblib.dump(clf, MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    if os.path.exists(PROCESSED_DATA_PATH):
        build_classification_model(PROCESSED_DATA_PATH)
    else:
        print("Please run preprocessing.py first to generate matches.csv")
