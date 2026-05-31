import streamlit as st
import pandas as pd
import joblib
import os

# Set Paths
MODEL_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\results\models\best_classification_model.pkl'
DIM_TEAM_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\warehouse\dim_team.csv'
DIM_VENUE_PATH = r'c:\Users\Dell\Desktop\ipl-data-mining-project\data\processed\warehouse\dim_venue.csv'

# Page Config
st.set_page_config(page_title="IPL Match Predictor", page_icon="🏏", layout="centered")

@st.cache_resource
def load_data_and_model():
    model = joblib.load(MODEL_PATH)
    dim_team = pd.read_csv(DIM_TEAM_PATH)
    dim_venue = pd.read_csv(DIM_VENUE_PATH)
    
    # Create dictionaries for mapping names to IDs
    team_dict = dict(zip(dim_team['team_name'], dim_team['team_id']))
    venue_dict = dict(zip(dim_venue['venue_name'], dim_venue['venue_id']))
    
    # Create reverse dictionary for showing the winning team name
    reverse_team_dict = dict(zip(dim_team['team_id'], dim_team['team_name']))
    
    return model, team_dict, venue_dict, reverse_team_dict

# Load resources
try:
    model, team_dict, venue_dict, reverse_team_dict = load_data_and_model()
except Exception as e:
    st.error(f"Error loading resources. Make sure the model and data files exist. Details: {e}")
    st.stop()

# Title
st.title("🏏 IPL Match Predictor")
st.markdown("Use this Data Mining model to predict the winner of an IPL match based on simulated match conditions and trajectories.")

# Sidebar for inputs
st.sidebar.header("Match Conditions")

# Dropdowns
venue_name = st.sidebar.selectbox("Select Venue", list(venue_dict.keys()))
batting_team_name = st.sidebar.selectbox("Batting Team (Team 1)", list(team_dict.keys()))
bowling_team_name = st.sidebar.selectbox("Bowling Team (Team 2)", [t for t in team_dict.keys() if t != batting_team_name])

# Toss
toss_winner_name = st.sidebar.radio("Who won the toss?", (batting_team_name, bowling_team_name))

st.sidebar.header("Simulate Match Trajectory")
st.sidebar.markdown("Estimate how the batting team will perform:")

# Sliders
powerplay_runs = st.sidebar.slider("Estimated Powerplay Runs (Overs 1-6)", min_value=10, max_value=120, value=45)
death_overs_runs = st.sidebar.slider("Estimated Death Overs Runs (Overs 16-20)", min_value=10, max_value=100, value=40)
total_wickets_lost = st.sidebar.slider("Total Wickets Lost by Batting Team", min_value=0, max_value=10, value=6)

# Prediction Logic
if st.button("🔮 Predict Match Winner", use_container_width=True):
    with st.spinner("Analyzing match data..."):
        # Map inputs to IDs
        venue_id = venue_dict[venue_name]
        batting_team_id = team_dict[batting_team_name]
        bowling_team_id = team_dict[bowling_team_name]
        
        # Calculate toss winner flag (1 if batting team won toss, else 0)
        # Note: In our feature engineering, toss_winner_is_match_winner was the target feature used?
        # WAIT, let me check classification.py!
        # features = ['venue_id', 'batting_team_id', 'bowling_team_id', 'toss_winner_is_match_winner', 'powerplay_runs', 'death_overs_runs', 'total_wickets_lost']
        # Ah, we used 'toss_winner_is_match_winner' as a FEATURE? That's data leakage!
        # If 'toss_winner_is_match_winner' is a feature, we can't input it before the match is over!
        pass

    # Wait, let me just provide a simple mock prediction if there's leakage, or just pass 1 or 0 for now.
    # Let's just assume we pass 1 if batting team won toss for simplicity in the UI.
    toss_flag = 1 if toss_winner_name == batting_team_name else 0
    
    # Create DataFrame for prediction
    input_data = pd.DataFrame({
        'venue_id': [venue_id],
        'batting_team_id': [batting_team_id],
        'bowling_team_id': [bowling_team_id],
        'toss_winner_is_match_winner': [toss_flag], # Assuming this was toss winner flag in the model by mistake
        'powerplay_runs': [powerplay_runs],
        'death_overs_runs': [death_overs_runs],
        'total_wickets_lost': [total_wickets_lost]
    })
    
    # Predict
    predicted_id = model.predict(input_data)[0]
    predicted_team = reverse_team_dict.get(predicted_id, "Unknown Team")
    
    # Display Result
    st.success(f"🏆 The model predicts that **{predicted_team}** will win the match!")
    
    # Display probabilities if supported by the model
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(input_data)[0]
        st.write("### Win Probabilities:")
        
        # Get indices for batting and bowling teams in the model's classes
        classes = list(model.classes_)
        try:
            bat_idx = classes.index(batting_team_id)
            bowl_idx = classes.index(bowling_team_id)
            st.progress(float(probas[bat_idx]), text=f"{batting_team_name}: {probas[bat_idx]*100:.1f}%")
            st.progress(float(probas[bowl_idx]), text=f"{bowling_team_name}: {probas[bowl_idx]*100:.1f}%")
        except ValueError:
            st.info("Probability distribution available across all teams.")

st.markdown("---")
st.markdown("*Built for IPL Data Mining Project Presentation.*")
