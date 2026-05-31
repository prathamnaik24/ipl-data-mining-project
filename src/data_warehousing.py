"""
Data Warehousing ETL Script for IPL Data
Transforms flat IPL.csv into Star Schema with Dimension and Fact tables
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class IPLDataWarehouse:
    """ETL pipeline for IPL data Star Schema transformation"""
    
    def __init__(self, raw_data_path, warehouse_output_path):
        """
        Initialize the data warehouse ETL pipeline
        
        Args:
            raw_data_path: Path to raw IPL.csv file
            warehouse_output_path: Directory to store generated warehouse tables
        """
        self.raw_data_path = raw_data_path
        self.warehouse_output_path = Path(warehouse_output_path)
        self.warehouse_output_path.mkdir(parents=True, exist_ok=True)
        self.df_raw = None
        
    def load_raw_data(self):
        """Load the raw IPL data"""
        logger.info(f"Loading raw data from {self.raw_data_path}...")
        self.df_raw = pd.read_csv(self.raw_data_path)
        logger.info(f"Raw data loaded: {self.df_raw.shape[0]} rows, {self.df_raw.shape[1]} columns")
        return self
    
    def create_dim_date(self):
        """
        Create dimension table for dates
        Extracts unique dates with day, month, year, season
        """
        logger.info("Creating dim_date table...")
        
        # Extract unique dates with their attributes
        dim_date = self.df_raw[['date', 'day', 'month', 'year', 'season']].drop_duplicates().reset_index(drop=True)
        
        # Create date_id (starting from 1)
        dim_date.insert(0, 'date_id', range(1, len(dim_date) + 1))
        
        # Ensure data types
        dim_date['date'] = pd.to_datetime(dim_date['date'])
        dim_date['day'] = dim_date['day'].astype('Int64')
        dim_date['month'] = dim_date['month'].astype('Int64')
        dim_date['year'] = dim_date['year'].astype('Int64')
        
        # Sort by date
        dim_date = dim_date.sort_values('date').reset_index(drop=True)
        
        output_path = self.warehouse_output_path / 'dim_date.csv'
        dim_date.to_csv(output_path, index=False)
        logger.info(f"dim_date created: {len(dim_date)} unique dates")
        
        self.dim_date = dim_date
        return self
    
    def create_dim_team(self):
        """
        Create dimension table for teams
        Extracts unique teams from batting_team and bowling_team columns
        """
        logger.info("Creating dim_team table...")
        
        # Get unique teams from both batting and bowling
        batting_teams = self.df_raw['batting_team'].unique()
        bowling_teams = self.df_raw['bowling_team'].unique()
        unique_teams = pd.Series(np.concatenate([batting_teams, bowling_teams])).unique()
        
        # Remove NaN values
        unique_teams = [t for t in unique_teams if pd.notna(t)]
        
        # Create dimension table
        dim_team = pd.DataFrame({
            'team_id': range(1, len(unique_teams) + 1),
            'team_name': sorted(unique_teams)
        })
        
        output_path = self.warehouse_output_path / 'dim_team.csv'
        dim_team.to_csv(output_path, index=False)
        logger.info(f"dim_team created: {len(dim_team)} unique teams")
        
        self.dim_team = dim_team
        return self
    
    def create_dim_venue(self):
        """
        Create dimension table for venues
        Extracts unique venues with their cities
        """
        logger.info("Creating dim_venue table...")
        
        # Extract unique venue-city pairs
        dim_venue = self.df_raw[['venue', 'city']].drop_duplicates().reset_index(drop=True)
        
        # Remove rows where venue is NaN
        dim_venue = dim_venue.dropna(subset=['venue']).reset_index(drop=True)
        
        # Create venue_id (starting from 1)
        dim_venue.insert(0, 'venue_id', range(1, len(dim_venue) + 1))
        
        # Rename columns to match schema
        dim_venue.rename(columns={'venue': 'venue_name'}, inplace=True)
        
        # Sort by venue_name
        dim_venue = dim_venue.sort_values('venue_name').reset_index(drop=True)
        
        output_path = self.warehouse_output_path / 'dim_venue.csv'
        dim_venue.to_csv(output_path, index=False)
        logger.info(f"dim_venue created: {len(dim_venue)} unique venues")
        
        self.dim_venue = dim_venue
        return self
    
    def create_fact_match(self):
        """
        Create fact table for matches
        One row per match with match-level metrics and foreign keys to dimensions
        """
        logger.info("Creating fact_match table...")
        
        # Extract match-level information (one row per match)
        fact_match = self.df_raw.groupby('match_id').agg({
            'date': 'first',
            'venue': 'first',
            'batting_team': 'first',
            'bowling_team': 'first',
            'toss_winner': 'first',
            'toss_decision': 'first',
            'match_won_by': 'first',
            'player_of_match': 'first'
        }).reset_index()
        
        # Create lookup dictionaries for foreign keys
        date_lookup = dict(zip(self.dim_date['date'], self.dim_date['date_id']))
        team_lookup = dict(zip(self.dim_team['team_name'], self.dim_team['team_id']))
        venue_lookup = dict(zip(self.dim_venue['venue_name'], self.dim_venue['venue_id']))
        
        # Convert dates to datetime for lookup
        fact_match['date'] = pd.to_datetime(fact_match['date'])
        self.dim_date['date'] = pd.to_datetime(self.dim_date['date'])
        
        # Create foreign key columns
        fact_match['date_id'] = fact_match['date'].map(
            dict(zip(self.dim_date['date'], self.dim_date['date_id']))
        )
        fact_match['venue_id'] = fact_match['venue'].map(venue_lookup)
        fact_match['batting_team_id'] = fact_match['batting_team'].map(team_lookup)
        fact_match['bowling_team_id'] = fact_match['bowling_team'].map(team_lookup)
        fact_match['toss_winner_id'] = fact_match['toss_winner'].map(team_lookup)
        fact_match['match_won_by_id'] = fact_match['match_won_by'].map(team_lookup)
        
        # Select and order columns
        fact_match = fact_match[[
            'match_id', 'date_id', 'venue_id', 'batting_team_id', 'bowling_team_id',
            'toss_winner_id', 'toss_decision', 'match_won_by_id', 'player_of_match'
        ]]
        
        output_path = self.warehouse_output_path / 'fact_match.csv'
        fact_match.to_csv(output_path, index=False)
        logger.info(f"fact_match created: {len(fact_match)} unique matches")
        
        self.fact_match = fact_match
        return self
    
    def create_fact_ball(self):
        """
        Create fact table for balls
        One row per ball bowled with ball-level metrics and denormalized keys
        """
        logger.info("Creating fact_ball table...")
        
        # Select relevant columns for ball-level facts
        fact_ball = self.df_raw[[
            'match_id', 'over', 'ball', 'batter', 'bowler',
            'runs_batter', 'runs_extras', 'runs_total',
            'wicket_kind'
        ]].copy()
        
        # Create is_wicket flag (1 if wicket occurred, 0 otherwise)
        fact_ball['is_wicket'] = (fact_ball['wicket_kind'].notna()).astype(int)
        
        # Fill NaN wicket_kind with empty string for consistency
        fact_ball['wicket_kind'] = fact_ball['wicket_kind'].fillna('')
        
        # Ensure numeric columns have correct data types
        fact_ball['match_id'] = fact_ball['match_id'].astype('int64')
        fact_ball['over'] = fact_ball['over'].astype('int64')
        fact_ball['ball'] = fact_ball['ball'].astype('int64')
        fact_ball['runs_batter'] = fact_ball['runs_batter'].astype('int64')
        fact_ball['runs_extras'] = pd.to_numeric(fact_ball['runs_extras'], errors='coerce').fillna(0).astype('int64')
        fact_ball['runs_total'] = fact_ball['runs_total'].astype('int64')
        
        output_path = self.warehouse_output_path / 'fact_ball.csv'
        fact_ball.to_csv(output_path, index=False)
        logger.info(f"fact_ball created: {len(fact_ball)} ball records")
        
        self.fact_ball = fact_ball
        return self
    
    def generate_schema_report(self):
        """Generate a report of the created star schema"""
        logger.info("\n" + "="*70)
        logger.info("STAR SCHEMA SUMMARY")
        logger.info("="*70)
        
        logger.info(f"\nDimension Tables:")
        logger.info(f"  dim_date:   {len(self.dim_date)} records")
        logger.info(f"  dim_team:   {len(self.dim_team)} records")
        logger.info(f"  dim_venue:  {len(self.dim_venue)} records")
        
        logger.info(f"\nFact Tables:")
        logger.info(f"  fact_match: {len(self.fact_match)} records")
        logger.info(f"  fact_ball:  {len(self.fact_ball)} records")
        
        logger.info(f"\nOutput Directory: {self.warehouse_output_path}")
        logger.info("="*70 + "\n")
        
        return self
    
    def run(self):
        """Execute the full ETL pipeline"""
        logger.info("Starting IPL Data Warehousing ETL Pipeline...")
        (self.load_raw_data()
         .create_dim_date()
         .create_dim_team()
         .create_dim_venue()
         .create_fact_match()
         .create_fact_ball()
         .generate_schema_report())
        logger.info("ETL Pipeline completed successfully!")


def main():
    """Main execution function"""
    # Define paths
    raw_data_path = Path('data/raw/IPL.csv')
    warehouse_output_path = Path('data/processed/warehouse')
    
    # Validate raw data exists
    if not raw_data_path.exists():
        logger.error(f"Raw data file not found: {raw_data_path}")
        return
    
    # Create and run the warehouse ETL
    warehouse = IPLDataWarehouse(raw_data_path, warehouse_output_path)
    warehouse.run()


if __name__ == '__main__':
    main()
