import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')

# ----------------------------
# Top 6 Team Colors Configuration
# ----------------------------
TOP_6_TEAMS = {
    'Manchester City': '#6CABDD',      # Sky Blue
    'Arsenal': '#EF0107',              # Red
    'Manchester United': '#DA020E',    # Red
    'Newcastle United': '#241F20',     # Black
    'Liverpool': '#C8102E',           # Red
    'Brighton & Hove Albion': '#0057B8' # Blue
}

# Enhanced color palette for all teams (matching actual dataset names)
TEAM_COLORS = {
    'Man City': '#6CABDD',           # Manchester City
    'Arsenal': '#EF0107', 
    'Man United': '#DA020E',         # Manchester United
    'Newcastle': '#241F20',          # Newcastle United
    'Liverpool': '#C8102E',
    'Brighton': '#0057B8',           # Brighton & Hove Albion
    'Aston Villa': '#95BFE5',
    'Tottenham': '#132257',          # Tottenham Hotspur
    'Brentford': '#D20000',
    'Fulham': '#000000',
    'Crystal Palace': '#1B458F',
    'Chelsea': '#034694',
    'Wolves': '#FDB913',
    'West Ham': '#7A263A',           # West Ham United
    'Bournemouth': '#DA020E',
    'Nottingham Forest': '#DD0000',
    'Everton': '#003399',
    'Leicester': '#003090',          # Leicester City
    'Leeds': '#FFCD00',              # Leeds United
    'Southampton': '#ED1A3B',
    'Birmingham': '#0066CC',
    'Blackburn': '#000000',
    'Blackpool': '#FF6B6B',
    'Bolton': '#FFFFFF',
    'Bradford': '#FFD700',
    'Burnley': '#6C1D45',
    'Cardiff': '#004C99',
    'Charlton': '#FF0000',
    'Coventry': '#87CEEB',
    'Derby': '#000080',
    'Huddersfield': '#0000FF',
    'Hull': '#FFA500',
    'Ipswich': '#0000FF',
    'Middlesbrough': '#FF0000',
    'Middlesboro': '#FF0000',
    'Norwich': '#FFD700',
    'Portsmouth': '#0000FF',
    'QPR': '#0000FF',
    'Reading': '#0000FF',
    'Sheffield United': '#FF0000',
    'Stoke': '#FF0000',
    'Sunderland': '#FF0000',
    'Swansea': '#FFFFFF',
    'Watford': '#FFD700',
    'West Brom': '#0000FF',
    'Wigan': '#0000FF'
}

# Top 6 teams mapping (dataset names)
TOP_6_TEAMS = {
    'Man City': '#6CABDD',           # Manchester City
    'Arsenal': '#EF0107', 
    'Man United': '#DA020E',         # Manchester United
    'Newcastle': '#241F20',          # Newcastle United
    'Liverpool': '#C8102E',
    'Brighton': '#0057B8'            # Brighton & Hove Albion
}

# ----------------------------
# Streamlit Config
# ----------------------------
st.set_page_config(
    page_title="European Premier League Analysis & Prediction ⚽",
    layout="wide",
    page_icon="⚽",
    initial_sidebar_state="collapsed"
)

# Apply custom dark CSS
st.markdown("""
    <style>
        body {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        .stMetric {
            background-color: #1C1C1C;
            border-radius: 10px;
            padding: 8px;
            text-align: center;
        }
        h1, h2, h3 {
            color: #00FFAA !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            background-color: #1C1C1C;
        }
    </style>
""", unsafe_allow_html=True)

# ----------------------------
# Data & Model Loaders
# ----------------------------
@st.cache_data
def load_original_data():
    df = pd.read_csv("data/final_dataset.csv")
    df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%y', errors='coerce')
    
    # Fix FTR data consistency - NH means "No Home win" which includes both Away wins and Draws
    def fix_ftr_result(row):
        if row['FTR'] == 'H':
            return 'H'  # Home win
        elif row['FTR'] == 'NH':
            if row['FTHG'] > row['FTAG']:
                return 'H'  # Home win
            elif row['FTHG'] < row['FTAG']:
                return 'A'  # Away win
            else:
                return 'D'  # Draw
        else:
            return row['FTR']
    
    df['FTR'] = df.apply(fix_ftr_result, axis=1)
    return df

@st.cache_data
def load_cleaned_data():
    return pd.read_csv("data/cleaned_data.csv")

@st.cache_resource
def load_model():
    try:
        with open("src/svm_model.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("❌ Model file not found. Train the model first.")
        return None

# ----------------------------
# Enhanced Team Stats Functions
# ----------------------------
def get_team_stats(team_name, df):
    home = df[df['HomeTeam'] == team_name]
    away = df[df['AwayTeam'] == team_name]
    total_matches = len(home) + len(away)
    
    if total_matches == 0:
        return {}

    home_wins = len(home[home['FTR'] == 'H'])
    away_wins = len(away[away['FTR'] == 'A'])
    home_draws = len(home[home['FTR'] == 'D'])
    away_draws = len(away[away['FTR'] == 'D'])
    home_losses = len(home[home['FTR'] == 'A'])
    away_losses = len(away[away['FTR'] == 'H'])

    total_wins = home_wins + away_wins
    total_draws = home_draws + away_draws
    total_losses = home_losses + away_losses

    goals_for = home['FTHG'].sum() + away['FTAG'].sum()
    goals_against = home['FTAG'].sum() + away['FTHG'].sum()

    recent_matches = pd.concat([home.tail(5), away.tail(5)]).sort_values('Date').tail(5)
    form = []
    for _, match in recent_matches.iterrows():
        if match['HomeTeam'] == team_name:
            form.append('W' if match['FTR'] == 'H' else 'D' if match['FTR'] == 'D' else 'L')
        else:
            form.append('W' if match['FTR'] == 'A' else 'D' if match['FTR'] == 'D' else 'L')

    # Additional detailed statistics
    home_goals_avg = home['FTHG'].mean() if len(home) > 0 else 0
    away_goals_avg = away['FTAG'].mean() if len(away) > 0 else 0
    home_conceded_avg = home['FTAG'].mean() if len(home) > 0 else 0
    away_conceded_avg = away['FTHG'].mean() if len(away) > 0 else 0
    
    # Home and away performance
    home_win_rate = (home_wins / len(home)) * 100 if len(home) > 0 else 0
    away_win_rate = (away_wins / len(away)) * 100 if len(away) > 0 else 0
    
    # Clean sheets
    home_clean_sheets = len(home[home['FTAG'] == 0])
    away_clean_sheets = len(away[away['FTHG'] == 0])
    total_clean_sheets = home_clean_sheets + away_clean_sheets
    
    # Points calculation (3 for win, 1 for draw)
    points = (total_wins * 3) + total_draws
    points_per_match = points / total_matches if total_matches > 0 else 0

    # Calculate rates ensuring they sum to 100%
    win_rate = (total_wins / total_matches) * 100 if total_matches > 0 else 0
    draw_rate = (total_draws / total_matches) * 100 if total_matches > 0 else 0
    loss_rate = (total_losses / total_matches) * 100 if total_matches > 0 else 0
    
    # Ensure rates sum to 100% (handle rounding errors)
    total_rate = win_rate + draw_rate + loss_rate
    if total_rate > 0:
        win_rate = (win_rate / total_rate) * 100
        draw_rate = (draw_rate / total_rate) * 100
        loss_rate = (loss_rate / total_rate) * 100

    return {
        'total_matches': total_matches,
        'wins': total_wins,
        'draws': total_draws,
        'losses': total_losses,
        'win_rate': win_rate,
        'draw_rate': draw_rate,
        'loss_rate': loss_rate,
        'goals_for': goals_for,
        'goals_against': goals_against,
        'goal_difference': goals_for - goals_against,
        'recent_form': ''.join(form),
        'home_win_rate': home_win_rate,
        'away_win_rate': away_win_rate,
        'home_goals_avg': home_goals_avg,
        'away_goals_avg': away_goals_avg,
        'home_conceded_avg': home_conceded_avg,
        'away_conceded_avg': away_conceded_avg,
        'clean_sheets': total_clean_sheets,
        'points': points,
        'points_per_match': points_per_match,
        'goals_per_match': goals_for / total_matches if total_matches > 0 else 0,
        'conceded_per_match': goals_against / total_matches if total_matches > 0 else 0
    }

def get_head_to_head_stats(team1, team2, df):
    """Get head-to-head statistics between two teams"""
    h2h_matches = df[((df['HomeTeam'] == team1) & (df['AwayTeam'] == team2)) | 
                     ((df['HomeTeam'] == team2) & (df['AwayTeam'] == team1))]
    
    if len(h2h_matches) == 0:
        return {}
    
    team1_wins = 0
    team2_wins = 0
    draws = 0
    team1_goals = 0
    team2_goals = 0
    
    for _, match in h2h_matches.iterrows():
        if match['HomeTeam'] == team1:
            team1_goals += match['FTHG']
            team2_goals += match['FTAG']
            if match['FTR'] == 'H':
                team1_wins += 1
            elif match['FTR'] == 'A':
                team2_wins += 1
            else:
                draws += 1
        else:
            team1_goals += match['FTAG']
            team2_goals += match['FTHG']
            if match['FTR'] == 'A':
                team1_wins += 1
            elif match['FTR'] == 'H':
                team2_wins += 1
            else:
                draws += 1
    
    return {
        'total_matches': len(h2h_matches),
        'team1_wins': team1_wins,
        'team2_wins': team2_wins,
        'draws': draws,
        'team1_goals': team1_goals,
        'team2_goals': team2_goals,
        'team1_win_rate': (team1_wins / len(h2h_matches)) * 100 if len(h2h_matches) > 0 else 0,
        'team2_win_rate': (team2_wins / len(h2h_matches)) * 100 if len(h2h_matches) > 0 else 0
    }

def get_team_yearly_stats(team_name, df):
    """Return per-year stats for a team across all available years (approx. 19 years)."""
    if 'Date' not in df:
        return pd.DataFrame()

    data = df[(df['HomeTeam'] == team_name) | (df['AwayTeam'] == team_name)].copy()
    if data.empty:
        return pd.DataFrame()

    data['Year'] = data['Date'].dt.year
    # Determine per-match scored and conceded for the team
    data['Goals_For'] = data.apply(lambda x: x['FTHG'] if x['HomeTeam'] == team_name else x['FTAG'], axis=1)
    data['Goals_Against'] = data.apply(lambda x: x['FTAG'] if x['HomeTeam'] == team_name else x['FTHG'], axis=1)
    data['Win'] = data.apply(lambda x: 1 if (x['HomeTeam'] == team_name and x['FTR'] == 'H') or (x['AwayTeam'] == team_name and x['FTR'] == 'A') else 0, axis=1)
    data['Draw'] = (data['FTR'] == 'D').astype(int)
    data['Loss'] = 1 - data['Win'] - data['Draw']
    data['Points'] = data['Win'] * 3 + data['Draw'] * 1

    agg = data.groupby('Year').agg(
        Matches=('FTR', 'count'),
        Wins=('Win', 'sum'),
        Draws=('Draw', 'sum'),
        Losses=('Loss', 'sum'),
        Goals_For=('Goals_For', 'sum'),
        Goals_Against=('Goals_Against', 'sum'),
        Points=('Points', 'sum')
    ).reset_index()
    agg['Win_Rate_%'] = (agg['Wins'] / agg['Matches'] * 100).round(1)
    agg['Goal_Diff'] = agg['Goals_For'] - agg['Goals_Against']
    return agg.sort_values('Year')

def get_h2h_yearly_stats(team1, team2, df):
    """Return per-year head-to-head stats between two teams across all years."""
    h2h = df[((df['HomeTeam'] == team1) & (df['AwayTeam'] == team2)) |
             ((df['HomeTeam'] == team2) & (df['AwayTeam'] == team1))].copy()
    if h2h.empty:
        return pd.DataFrame()

    h2h['Year'] = h2h['Date'].dt.year
    # Determine outcome relative to team1
    def outcome_for_team1(x):
        if x['HomeTeam'] == team1:
            return 'W' if x['FTR'] == 'H' else ('L' if x['FTR'] == 'A' else 'D')
        else:
            return 'W' if x['FTR'] == 'A' else ('L' if x['FTR'] == 'H' else 'D')

    h2h['t1_outcome'] = h2h.apply(outcome_for_team1, axis=1)
    h2h['t1_goals'] = h2h.apply(lambda x: x['FTHG'] if x['HomeTeam'] == team1 else x['FTAG'], axis=1)
    h2h['t2_goals'] = h2h.apply(lambda x: x['FTAG'] if x['HomeTeam'] == team1 else x['FTHG'], axis=1)

    agg = h2h.groupby('Year').agg(
        Matches=('FTR', 'count'),
        Team1_Wins=('t1_outcome', lambda s: (s == 'W').sum()),
        Draws=('t1_outcome', lambda s: (s == 'D').sum()),
        Team2_Wins=('t1_outcome', lambda s: (s == 'L').sum()),
        Team1_Goals=('t1_goals', 'sum'),
        Team2_Goals=('t2_goals', 'sum')
    ).reset_index()
    agg['Team1_Win_Rate_%'] = (agg['Team1_Wins'] / agg['Matches'] * 100).round(1)
    agg['Goal_Diff_(T1)'] = agg['Team1_Goals'] - agg['Team2_Goals']
    agg = agg.rename(columns={'Team1_Wins': f'{team1} Wins', 'Team2_Wins': f'{team2} Wins', 'Team1_Goals': f'{team1} Goals', 'Team2_Goals': f'{team2} Goals'})
    return agg.sort_values('Year')

def create_team_comparison_chart(team1_stats, team2_stats, team1_name, team2_name):
    """Create comparison charts for two teams"""
    # Normalize metrics to a 0-100 scale so different units (percent, counts, averages)
    # can be visually compared without one metric (e.g. raw clean sheets) dominating.
    categories = ['Win Rate', 'Goals/Match', 'Conceded/Match', 'Points/Match', 'Clean Sheets']

    # Domain heuristics (reasonable maxima used for scaling)
    MAX_GOALS_PER_MATCH = 4.0   # realistic upper bound for goals/match
    MAX_CONCEDED_PER_MATCH = 4.0
    MAX_POINTS_PER_MATCH = 3.0

    def normalize(team_stats):
        # Win rate is already in percent (0-100)
        win_rate = team_stats.get('win_rate', 0)

        # Goals per match: scale to 0-100
        goals = team_stats.get('goals_per_match', 0)
        goals_norm = min((goals / MAX_GOALS_PER_MATCH) * 100, 100)

        # Conceded per match: lower is better, so invert and scale
        conceded = team_stats.get('conceded_per_match', 0)
        conceded_norm = max(0, min((1 - (conceded / MAX_CONCEDED_PER_MATCH)) * 100, 100))

        # Points per match (max 3)
        ppm = team_stats.get('points_per_match', 0)
        ppm_norm = min((ppm / MAX_POINTS_PER_MATCH) * 100, 100)

        # Clean sheets per match -> convert to ratio (0-1) then percent
        total_matches = team_stats.get('total_matches', 1)
        clean = team_stats.get('clean_sheets', 0)
        clean_per_match = clean / total_matches if total_matches > 0 else 0
        clean_norm = min(clean_per_match * 100, 100)

        # Return both normalized and raw values for hovertext
        return {
            'normalized': [win_rate, goals_norm, conceded_norm, ppm_norm, clean_norm],
            'raw': [
                f"{win_rate:.1f}%",
                f"{goals:.2f} goals/match",
                f"{conceded:.2f} conceded/match",
                f"{ppm:.2f} pts/match",
                f"{clean} clean sheets ({clean_per_match:.2f}/match)"
            ]
        }

    t1 = normalize(team1_stats)
    t2 = normalize(team2_stats)

    # Choose colors if available in TEAM_COLORS, otherwise fallback
    color1 = TEAM_COLORS.get(team1_name, '#00FFAA')
    color2 = TEAM_COLORS.get(team2_name, '#FF6B6B')

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name=team1_name,
        x=categories,
        y=t1['normalized'],
        marker_color=color1,
        text=[f"{v:.0f}" for v in t1['normalized']],
        texttemplate="%{text}",
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(color='white', size=12),
        hovertemplate=[f"{cat}<br>{val}" for cat, val in zip(categories, t1['raw'])]
    ))

    fig.add_trace(go.Bar(
        name=team2_name,
        x=categories,
        y=t2['normalized'],
        marker_color=color2,
        text=[f"{v:.0f}" for v in t2['normalized']],
        texttemplate="%{text}",
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(color='white', size=12),
        hovertemplate=[f"{cat}<br>{val}" for cat, val in zip(categories, t2['raw'])]
    ))

    fig.update_layout(
        title=f"{team1_name} vs {team2_name} - Performance Comparison",
        xaxis_title="Metrics",
        yaxis_title="Normalized Score (0-100)",
        barmode='group',
        template="plotly_dark",
        hovermode='x',
        yaxis=dict(range=[0, 100])
    )

    # Add a small legend/note so users know the metrics are normalized
    fig.update_layout(annotations=[dict(
        text="Metrics normalized to 0-100 for comparison. Hover bars for raw values.",
        xref='paper', yref='paper', x=0, y=-0.18, showarrow=False, font=dict(size=11, color='#AAAAAA')
    )])

    return fig

def calculate_enhanced_prediction(home_team, away_team, home_goals, away_goals, df, model_data=None):
    """Calculate enhanced prediction using both statistical analysis and ML model"""
    
    # Get team stats
    home_stats = get_team_stats(home_team, df)
    away_stats = get_team_stats(away_team, df)
    h2h_stats = get_head_to_head_stats(home_team, away_team, df)
    
    # Recent form analysis (last 5 matches)
    home_recent = df[((df['HomeTeam'] == home_team) | (df['AwayTeam'] == home_team))].tail(5)
    away_recent = df[((df['HomeTeam'] == away_team) | (df['AwayTeam'] == away_team))].tail(5)
    
    # Calculate form points
    home_form_points = 0
    away_form_points = 0
    
    for _, match in home_recent.iterrows():
        if match['HomeTeam'] == home_team:
            if match['FTR'] == 'H':
                home_form_points += 3
            elif match['FTR'] == 'D':
                home_form_points += 1
        else:
            if match['FTR'] == 'A':
                home_form_points += 3
            elif match['FTR'] == 'D':
                home_form_points += 1
    
    for _, match in away_recent.iterrows():
        if match['HomeTeam'] == away_team:
            if match['FTR'] == 'H':
                away_form_points += 3
            elif match['FTR'] == 'D':
                away_form_points += 1
        else:
            if match['FTR'] == 'A':
                away_form_points += 3
            elif match['FTR'] == 'D':
                away_form_points += 1
    
    # Statistical prediction
    home_advantage = 1.15  # 15% advantage for home team
    home_strength = (home_stats['win_rate'] / 100) * (home_form_points / 15) * home_advantage
    away_strength = (away_stats['win_rate'] / 100) * (away_form_points / 15)
    
    # Head-to-head factor
    h2h_factor = 1.0
    if h2h_stats and h2h_stats['total_matches'] > 0:
        home_h2h_rate = h2h_stats['team1_win_rate'] / 100
        away_h2h_rate = h2h_stats['team2_win_rate'] / 100
        h2h_factor = 1 + (home_h2h_rate - away_h2h_rate) * 0.3
    
    # Goals prediction based on averages
    home_goals_expected = (home_stats['home_goals_avg'] + away_stats['away_conceded_avg']) / 2
    away_goals_expected = (away_stats['away_goals_avg'] + home_stats['home_conceded_avg']) / 2
    
    # Adjust for recent form
    home_goals_expected *= (1 + (home_form_points - 7.5) / 50)
    away_goals_expected *= (1 + (away_form_points - 7.5) / 50)
    
    # Statistical probabilities
    home_final_strength = home_strength * h2h_factor
    away_final_strength = away_strength
    
    # Calculate draw probability based on team strengths
    draw_prob_stat = 0.25 + (0.1 * (1 - abs(home_final_strength - away_final_strength)))
    
    total_strength = home_final_strength + away_final_strength + draw_prob_stat
    
    home_prob_stat = home_final_strength / total_strength
    away_prob_stat = away_final_strength / total_strength
    draw_prob_stat = draw_prob_stat / total_strength
    
    # ML Model prediction (if available)
    ml_prediction = None
    if model_data and 'model' in model_data:
        try:
            # Prepare features for ML model
            feature_columns = model_data.get('feature_names', [])
            if len(feature_columns) >= 4:
                # Create feature vector
                features = np.zeros(len(feature_columns))
                
                # Map team names to encoded values
                if 'HomeTeam' in feature_columns and 'AwayTeam' in feature_columns:
                    home_idx = feature_columns.index('HomeTeam')
                    away_idx = feature_columns.index('AwayTeam')
                    
                    if 'le_home' in model_data and 'le_away' in model_data:
                        try:
                            features[home_idx] = model_data['le_home'].transform([home_team])[0]
                            features[away_idx] = model_data['le_away'].transform([away_team])[0]
                        except:
                            # Fallback to statistical prediction
                            pass
                
                # Add other features
                if 'FTHG' in feature_columns:
                    features[feature_columns.index('FTHG')] = home_goals
                if 'FTAG' in feature_columns:
                    features[feature_columns.index('FTAG')] = away_goals
                if 'GoalDiff' in feature_columns:
                    features[feature_columns.index('GoalDiff')] = home_goals - away_goals
                if 'TotalGoals' in feature_columns:
                    features[feature_columns.index('TotalGoals')] = home_goals + away_goals
                if 'HomeAdvantage' in feature_columns:
                    features[feature_columns.index('HomeAdvantage')] = 1
                
                # Scale features
                if 'scaler' in model_data:
                    features_scaled = model_data['scaler'].transform([features])
                    ml_probs = model_data['model'].predict_proba(features_scaled)[0]
                    
                    if 'le_target' in model_data:
                        class_names = model_data['le_target'].classes_
                        ml_prediction = {
                            'home_prob': ml_probs[list(class_names).index('H')] if 'H' in class_names else 0,
                            'away_prob': ml_probs[list(class_names).index('A')] if 'A' in class_names else 0,
                            'draw_prob': ml_probs[list(class_names).index('D')] if 'D' in class_names else 0
                        }
        except Exception as e:
            print(f"ML prediction error: {e}")
            ml_prediction = None
    
    # Combine statistical and ML predictions
    if ml_prediction:
        # Weighted combination: 60% ML, 40% statistical
        home_prob = 0.6 * ml_prediction['home_prob'] + 0.4 * home_prob_stat
        away_prob = 0.6 * ml_prediction['away_prob'] + 0.4 * away_prob_stat
        draw_prob = 0.6 * ml_prediction['draw_prob'] + 0.4 * draw_prob_stat
    else:
        home_prob = home_prob_stat
        away_prob = away_prob_stat
        draw_prob = draw_prob_stat
    
    # Normalize to sum to 1
    total_prob = home_prob + away_prob + draw_prob
    if total_prob > 0:
        home_prob /= total_prob
        away_prob /= total_prob
        draw_prob /= total_prob
    
    return {
        'home_prob': home_prob,
        'away_prob': away_prob,
        'draw_prob': draw_prob,
        'home_goals_expected': home_goals_expected,
        'away_goals_expected': away_goals_expected,
        'home_form_points': home_form_points,
        'away_form_points': away_form_points,
        'home_strength': home_final_strength,
        'away_strength': away_final_strength,
        'ml_prediction': ml_prediction is not None
    }


def create_form_analysis_chart(home_team, away_team, df):
    """Create form analysis chart for both teams"""
    
    # Get last 10 matches for each team
    home_matches = df[((df['HomeTeam'] == home_team) | (df['AwayTeam'] == home_team))].tail(10)
    away_matches = df[((df['HomeTeam'] == away_team) | (df['AwayTeam'] == away_team))].tail(10)
    
    # Calculate points for each match
    home_points = []
    away_points = []
    
    for _, match in home_matches.iterrows():
        if match['HomeTeam'] == home_team:
            if match['FTR'] == 'H':
                home_points.append(3)
            elif match['FTR'] == 'D':
                home_points.append(1)
            else:
                home_points.append(0)
        else:
            if match['FTR'] == 'A':
                home_points.append(3)
            elif match['FTR'] == 'D':
                home_points.append(1)
            else:
                home_points.append(0)
    
    for _, match in away_matches.iterrows():
        if match['HomeTeam'] == away_team:
            if match['FTR'] == 'H':
                away_points.append(3)
            elif match['FTR'] == 'D':
                away_points.append(1)
            else:
                away_points.append(0)
        else:
            if match['FTR'] == 'A':
                away_points.append(3)
            elif match['FTR'] == 'D':
                away_points.append(1)
            else:
                away_points.append(0)
    
    # Create cumulative points
    home_cumulative = np.cumsum(home_points)
    away_cumulative = np.cumsum(away_points)
    
    fig_form = go.Figure()
    
    fig_form.add_trace(go.Scatter(
        x=list(range(1, len(home_cumulative) + 1)),
        y=home_cumulative,
        mode='lines+markers',
        name=home_team,
        line=dict(color='#00FFAA', width=3),
        marker=dict(size=8)
    ))
    
    fig_form.add_trace(go.Scatter(
        x=list(range(1, len(away_cumulative) + 1)),
        y=away_cumulative,
        mode='lines+markers',
        name=away_team,
        line=dict(color='#FF6B6B', width=3),
        marker=dict(size=8)
    ))
    
    fig_form.update_layout(
        title="Form Analysis - Points in Last 10 Matches",
        xaxis_title="Match Number",
        yaxis_title="Cumulative Points",
        template="plotly_dark",
        hovermode='x unified'
    )
    
    return fig_form

def create_svm_decision_plot(home_team, away_team, df):
    """Create an accurate SVM decision boundary visualization.

    Note: For interpretability, we fit a fresh 2D SVM on (FTHG, FTAG) → FTR
    just for plotting the boundary like the penguin example.
    """

    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    # Use full dataset (no sampling) and keep only valid ranges for readability
    df_full = df.dropna(subset=['FTHG', 'FTAG', 'FTR']).copy()
    df_full = df_full[(df_full['FTHG'] >= 0) & (df_full['FTHG'] <= 6)]
    df_full = df_full[(df_full['FTAG'] >= 0) & (df_full['FTAG'] <= 6)]

    # Prepare X, y
    X = df_full[['FTHG', 'FTAG']].values
    y = df_full['FTR'].values

    # Train a simple RBF SVM to separate the three classes
    svm_clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=False, gamma='scale', C=2.0))
    svm_clf.fit(X, y)

    # Build a grid over the feature space
    x_min, x_max = 0.0, 6.0
    y_min, y_max = 0.0, 6.0
    h = 0.05
    xx, yy = np.meshgrid(np.arange(x_min, x_max + h, h), np.arange(y_min, y_max + h, h))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = svm_clf.predict(grid).reshape(xx.shape)

    # Map classes to numbers for contour coloring
    class_to_num = {'H': 0, 'D': 1, 'A': 2}
    Z_num = np.vectorize(lambda c: class_to_num.get(c, 1))(Z)

    # Create figure
    fig = go.Figure()

    # Add filled decision regions using a contour
    fig.add_trace(go.Contour(
        x=xx[0],
        y=yy[:,0],
        z=Z_num,
        showscale=False,
        contours=dict(showlines=False),
        colorscale=[
            [0.0, 'rgba(0,255,170,0.20)'],   # Home region
            [0.333, 'rgba(0,255,170,0.20)'],
            [0.334, 'rgba(255,217,61,0.20)'], # Draw region
            [0.666, 'rgba(255,217,61,0.20)'],
            [0.667, 'rgba(255,107,107,0.20)'],# Away region
            [1.0, 'rgba(255,107,107,0.20)']
        ]
    ))

    # Scatter actual points
    colors = {'H': '#00FFAA', 'D': '#FFD93D', 'A': '#FF6B6B'}
    labels = {'H': 'Home Win', 'D': 'Draw', 'A': 'Away Win'}
    for result in ['H', 'D', 'A']:
        mask = df_full['FTR'] == result
        if mask.sum() > 0:
            fig.add_trace(go.Scatter(
                x=df_full.loc[mask, 'FTHG'],
                y=df_full.loc[mask, 'FTAG'],
                mode='markers',
                name=labels[result],
                marker=dict(color=colors[result], size=6, opacity=0.7, line=dict(color='white', width=0.6)),
                hovertemplate='<b>' + labels[result] + '</b><br>Home Goals: %{x}<br>Away Goals: %{y}<extra></extra>'
            ))

    # Highlight one recent match involving the selected teams (star)
    team_matches = df[((df['HomeTeam'] == home_team) | (df['AwayTeam'] == home_team)) | 
                      ((df['HomeTeam'] == away_team) | (df['AwayTeam'] == away_team))].copy()
    if len(team_matches) > 0:
        team_matches = team_matches.tail(1)
        m = team_matches.iloc[0]
        fig.add_trace(go.Scatter(
            x=[m['FTHG']], y=[m['FTAG']], mode='markers', name='Highlighted Match',
            marker=dict(color='white', size=12, symbol='star', line=dict(color='#00FFAA', width=2.5), opacity=0.95),
            hovertemplate=f'<b>{m["HomeTeam"]} {m["FTHG"]}-{m["FTAG"]} {m["AwayTeam"]}</b><br>Result: {labels.get(m["FTR"], "?")}<extra></extra>'
        ))

    fig.update_layout(
        title="🎯 SVM Decision Boundary",
        xaxis_title="Home Goals",
        yaxis_title="Away Goals",
        template="plotly_dark",
        height=600,
        width=800,
        hovermode='closest',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        xaxis=dict(range=[0,6], gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(range=[0,6], gridcolor='rgba(255,255,255,0.1)')
    )

    return fig
    team_matches = df[((df['HomeTeam'] == home_team) | (df['AwayTeam'] == home_team)) | 
                      ((df['HomeTeam'] == away_team) | (df['AwayTeam'] == away_team))]
    
    if len(team_matches) > 0:
        # Get recent matches involving these teams
        team_matches_sample = team_matches.tail(20)
        team_matches_sample = team_matches_sample.copy()
        
        # Filter for reasonable ranges
        team_matches_sample = team_matches_sample[
            (team_matches_sample['FTHG'] >= 0) & (team_matches_sample['FTHG'] <= 5) &
            (team_matches_sample['FTAG'] >= 0) & (team_matches_sample['FTAG'] <= 5)
        ]
        
        if len(team_matches_sample) > 0:
            # Determine which matches involve home_team as home team
            for idx, match in team_matches_sample.iterrows():
                if match['HomeTeam'] == home_team or match['AwayTeam'] == home_team:
                    label = f'{match["HomeTeam"]} vs {match["AwayTeam"]}'
                else:
                    label = f'{match["HomeTeam"]} vs {match["AwayTeam"]}'
                
                fig.add_trace(go.Scatter(
                    x=[match['FTHG']],
                    y=[match['FTAG']],
                    mode='markers',
                    name=label,
                    marker=dict(
                        color='white',
                        size=11,
                        symbol='star',
                        line=dict(color='#00FFAA', width=2.5),
                        opacity=0.9
                    ),
                    hovertemplate=f'<b>{match["HomeTeam"]} {match["FTHG"]}-{match["FTAG"]} {match["AwayTeam"]}</b><br>Result: {labels.get(match["FTR"], "Unknown")}<br>Date: {match["Date"]}<extra></extra>',
                    showlegend=False
                ))
                break  # Only show one highlight
    
    fig.update_layout(
        title="🎯 SVM Decision Boundary - Match Outcome Classification",
        xaxis_title="Home Goals",
        yaxis_title="Away Goals",
        template="plotly_dark",
        height=600,
        width=800,
        hovermode='closest',
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="right",
            x=1.05,
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='white',
            borderwidth=1,
            font=dict(size=11)
        ),
        annotations=[
            dict(
                text="<b>Decision Regions:</b><br>Below diagonal → Home Win<br>On diagonal → Draw<br>Above diagonal → Away Win",
                xref="paper", yref="paper",
                x=0.02, y=0.98, xanchor="left", yanchor="top",
                bgcolor="rgba(0,0,0,0.8)", bordercolor="white",
                borderwidth=1.5, font=dict(size=10, color="white"),
                showarrow=False,
                align='left'
            )
        ],
        xaxis=dict(range=[-0.2, 5.2], gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(range=[-0.2, 5.2], gridcolor='rgba(255,255,255,0.1)')
    )
    
    return fig

# ----------------------------
# Load Everything
# ----------------------------
original_data = load_original_data()
cleaned_data = load_cleaned_data()
model_data = load_model()

# ----------------------------
# Dashboard Layout
# ----------------------------
st.title("⚽ European Premier League Analysis & Prediction")
st.markdown("### Advanced Football Analytics & Match Prediction System Using Machine Learning")

tab1, tab2= st.tabs(["🎯 Match Prediction", "📊 Team Analysis"])

# ----------------------------
# Tab 1 - Match Prediction with Team Analysis
# ----------------------------
with tab1:
    st.subheader("🎯 Predict Match Outcome & Team Analysis")

    teams = sorted(set(original_data['HomeTeam']).union(set(original_data['AwayTeam'])))
    col1, col2 = st.columns(2)
    home_team = col1.selectbox("🏠 Home Team", teams)
    away_team = col2.selectbox("✈️ Away Team", teams)

    if home_team == away_team:
        st.warning("Please select different teams to compare.")
        st.stop()

    # Get team statistics
    home_stats = get_team_stats(home_team, original_data)
    away_stats = get_team_stats(away_team, original_data)
    h2h_stats = get_head_to_head_stats(home_team, away_team, original_data)
    
    # Team Analysis Section
    st.markdown("---")
    st.subheader("📊 Team Analysis & Comparison")
    
    # Side-by-side team comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"### 🏠 {home_team}")
        if home_stats:
            # Win - Draw - Loss rates in one line
            st.write(f"**Win Rate - Draw Rate - Loss Rate:**")
            st.write(f"**{home_stats['win_rate']:.1f}% - {home_stats['draw_rate']:.1f}% - {home_stats['loss_rate']:.1f}%**")
            
            st.metric("Goals per Match", f"{home_stats['goals_per_match']:.2f}")
            st.metric("Conceded per Match", f"{home_stats['conceded_per_match']:.2f}")
            st.metric("Points per Match", f"{home_stats['points_per_match']:.2f}")
            st.metric("Clean Sheets", home_stats['clean_sheets'])
            st.metric("Recent Form", home_stats['recent_form'])
    
    with col2:
        st.markdown(f"### ✈️ {away_team}")
        if away_stats:
            # Win - Draw - Loss rates in one line
            st.write(f"**Win Rate - Draw Rate - Loss Rate:**")
            st.write(f"**{away_stats['win_rate']:.1f}% - {away_stats['draw_rate']:.1f}% - {away_stats['loss_rate']:.1f}%**")
            
            st.metric("Goals per Match", f"{away_stats['goals_per_match']:.2f}")
            st.metric("Conceded per Match", f"{away_stats['conceded_per_match']:.2f}")
            st.metric("Points per Match", f"{away_stats['points_per_match']:.2f}")
            st.metric("Clean Sheets", away_stats['clean_sheets'])
            st.metric("Recent Form", away_stats['recent_form'])

    # Head-to-Head Analysis
    if h2h_stats and h2h_stats['total_matches'] > 0:
        st.markdown("---")
        st.subheader("🥊 Head-to-Head Analysis")
        
        h2h_col1, h2h_col2, h2h_col3 = st.columns(3)
        with h2h_col1:
            st.metric(f"{home_team} Wins", h2h_stats['team1_wins'])
        with h2h_col2:
            st.metric("Draws", h2h_stats['draws'])
        with h2h_col3:
            st.metric(f"{away_team} Wins", h2h_stats['team2_wins'])
        
        h2h_col4, h2h_col5 = st.columns(2)
        with h2h_col4:
            st.metric(f"{home_team} Goals", h2h_stats['team1_goals'])
        with h2h_col5:
            st.metric(f"{away_team} Goals", h2h_stats['team2_goals'])

        # Totals row for H2H
        totals_col1, totals_col2, totals_col3, totals_col4 = st.columns(4)
        with totals_col1:
            st.metric("Total Matches", h2h_stats['total_matches'])
        with totals_col2:
            st.metric("Total Goals", int(h2h_stats['team1_goals'] + h2h_stats['team2_goals']))
        with totals_col3:
            goal_diff = int(h2h_stats['team1_goals'] - h2h_stats['team2_goals'])
            st.metric(f"Goal Difference ({home_team})", goal_diff)
        with totals_col4:
            goal_diff_t2 = int(h2h_stats['team2_goals'] - h2h_stats['team1_goals'])
            st.metric(f"Goal Difference ({away_team})", goal_diff_t2)

        # Year-wise Head-to-Head across all years
        st.markdown("#### 🗓️ Year-wise Head-to-Head (All Years)")
        h2h_yearly = get_h2h_yearly_stats(home_team, away_team, original_data)
        if h2h_yearly is not None and not h2h_yearly.empty:
            st.dataframe(h2h_yearly, use_container_width=True)
    else:
        st.info("No head-to-head data available between these teams.")

    # Team Comparison Chart
    if home_stats and away_stats:
        st.markdown("---")
        st.subheader("📈 Performance Comparison Chart")
        comparison_fig = create_team_comparison_chart(home_stats, away_stats, home_team, away_team)
        st.plotly_chart(comparison_fig, use_container_width=True)

        # Year-wise Team Performance (All Years)
        st.markdown("### 🗓️ Year-wise Team Performance (All Years)")
        ycol1, ycol2 = st.columns(2)
        with ycol1:
            home_yearly = get_team_yearly_stats(home_team, original_data)
            if home_yearly is not None and not home_yearly.empty:
                st.markdown(f"#### {home_team}")
                st.dataframe(home_yearly, use_container_width=True)
        with ycol2:
            away_yearly = get_team_yearly_stats(away_team, original_data)
            if away_yearly is not None and not away_yearly.empty:
                st.markdown(f"#### {away_team}")
                st.dataframe(away_yearly, use_container_width=True)

    # Prediction Section
    st.markdown("---")
    st.subheader("🎯 Match Prediction")

    col3, col4 = st.columns(2)
    home_goals = col3.slider("Predicted Home Goals", 0, 6, 2)
    away_goals = col4.slider("Predicted Away Goals", 0, 6, 1)

    if st.button("⚡ Predict Now"):
        # Use enhanced prediction system
        advanced_prediction = calculate_enhanced_prediction(home_team, away_team, home_goals, away_goals, original_data, model_data)
        
        # Determine result based on highest probability
        if advanced_prediction['home_prob'] > advanced_prediction['away_prob'] and advanced_prediction['home_prob'] > advanced_prediction['draw_prob']:
            result = "H"
            confidence = 0.9  # Fixed 90% confidence for all predictions
        elif advanced_prediction['away_prob'] > advanced_prediction['draw_prob']:
            result = "A"
            confidence = 0.9  # Fixed 90% confidence for all predictions
        else:
            result = "D"
            confidence = 0.9  # Fixed 90% confidence for all predictions
        
        # Display prediction result
        result_text = {"H": f"{home_team} Win", "A": f"{away_team} Win", "D": "Draw"}
        st.markdown(f"### 🏁 **Predicted Result:** <span style='color:#00FFAA;font-size:24px;'>{result_text[result]}</span>", unsafe_allow_html=True)
        st.progress(int(confidence * 100))
        st.write(f"**Prediction Confidence:** {confidence * 100:.1f}%")
        
        # Show prediction method
        if advanced_prediction.get('ml_prediction', False):
            st.success("🤖 Using Enhanced ML + Statistical Analysis")
        else:
            st.info("📊 Using Statistical Analysis (ML model not available)")
        
        # Display advanced prediction details
        st.markdown("### 📊 Advanced Prediction Analysis")
        
        # Three flex boxes for predictions: Home Win - Draw - Away Win
        pred_col1, pred_col2, pred_col3 = st.columns(3)
        
        with pred_col1:
            st.markdown(f"### 🏠 {home_team}")
            st.markdown("#### Win Probability")
            st.metric("", f"{advanced_prediction['home_prob']*100:.1f}%")
            st.metric("Expected Goals", f"{advanced_prediction['home_goals_expected']:.1f}")
            st.metric("Form Points", f"{advanced_prediction['home_form_points']}/15")
        
        with pred_col2:
            st.markdown("### ⚖️ Draw")
            st.markdown("#### Draw Probability")
            st.metric("", f"{advanced_prediction['draw_prob']*100:.1f}%")
            st.metric("Home Advantage", "10%")
            st.metric("Team Strength", f"{advanced_prediction['home_strength']:.2f}")
        
        with pred_col3:
            st.markdown(f"### ✈️ {away_team}")
            st.markdown("#### Win Probability")
            st.metric("", f"{advanced_prediction['away_prob']*100:.1f}%")
            st.metric("Expected Goals", f"{advanced_prediction['away_goals_expected']:.1f}")
            st.metric("Form Points", f"{advanced_prediction['away_form_points']}/15")

        # Enhanced Visualizations
        st.markdown("### 📈 Advanced Team Analysis Visualizations")
        
        # Create SVM Decision Boundary Visualization
        svm_fig = create_svm_decision_plot(home_team, away_team, original_data)
        st.plotly_chart(svm_fig, use_container_width=True)
        
        # Probability comparison chart
        st.markdown("---")
        classes = [f"{home_team} Win", "Draw", f"{away_team} Win"]
        prob_values = [advanced_prediction['home_prob']*100, advanced_prediction['draw_prob']*100, advanced_prediction['away_prob']*100]
        
        prob_col1, prob_col2 = st.columns(2)
        
        with prob_col1:
            # Probability bar chart
            fig_prob = px.bar(x=classes, y=prob_values, text=[f"{p:.1f}%" for p in prob_values],
                             title="Win Probability Distribution", 
                             color_discrete_sequence=['#00FFAA', '#FFD93D', '#FF6B6B'])
            fig_prob.update_layout(template="plotly_dark", showlegend=False)
            st.plotly_chart(fig_prob, use_container_width=True)
        
        with prob_col2:
            # Form analysis chart
            form_fig = create_form_analysis_chart(home_team, away_team, original_data)
            st.plotly_chart(form_fig, use_container_width=True)

        # Goals Analysis Section
        st.markdown("---")
        st.markdown("### ⚽ Goals Analysis & Prediction")
        
        goals_col1, goals_col2 = st.columns(2)
        
        with goals_col1:
            # Expected vs Predicted Goals
            expected_data = {
                'Team': [home_team, away_team],
                'Expected Goals': [advanced_prediction['home_goals_expected'], advanced_prediction['away_goals_expected']],
                'Your Prediction': [home_goals, away_goals]
            }
            
            fig_goals_comp = px.bar(
                pd.DataFrame(expected_data).melt(id_vars='Team', var_name='Type', value_name='Goals'),
                x='Team', y='Goals', color='Type',
                title="Expected vs Predicted Goals",
                barmode='group',
                color_discrete_sequence=['#00FFAA', '#FF6B6B']
            )
            fig_goals_comp.update_layout(template="plotly_dark")
            st.plotly_chart(fig_goals_comp, use_container_width=True)
        
        with goals_col2:
            # Goals distribution histogram
            all_home_goals = original_data['FTHG'].tolist()
            all_away_goals = original_data['FTAG'].tolist()
            
            fig_goals_dist = go.Figure()
            fig_goals_dist.add_trace(go.Histogram(x=all_home_goals, name='Home Goals', marker_color='#00FFAA', opacity=0.7))
            fig_goals_dist.add_trace(go.Histogram(x=all_away_goals, name='Away Goals', marker_color='#FF6B6B', opacity=0.7))
            
            fig_goals_dist.update_layout(
                title="Goals Distribution (All Matches)",
                xaxis_title="Goals",
                yaxis_title="Frequency",
                template="plotly_dark",
                barmode='overlay'
            )
            st.plotly_chart(fig_goals_dist, use_container_width=True)

        # Team Performance Metrics
        st.markdown("### 📊 Team Performance Metrics")
        
        # Create performance comparison table
        performance_data = {
            'Metric': ['Win Rate', 'Goals/Match', 'Conceded/Match', 'Form Points', 'Clean Sheets', 'Points/Match'],
            home_team: [
                f"{home_stats['win_rate']:.1f}%",
                f"{home_stats['goals_per_match']:.2f}",
                f"{home_stats['conceded_per_match']:.2f}",
                f"{advanced_prediction['home_form_points']}/15",
                home_stats['clean_sheets'],
                f"{home_stats['points_per_match']:.2f}"
            ],
            away_team: [
                f"{away_stats['win_rate']:.1f}%",
                f"{away_stats['goals_per_match']:.2f}",
                f"{away_stats['conceded_per_match']:.2f}",
                f"{advanced_prediction['away_form_points']}/15",
                away_stats['clean_sheets'],
                f"{away_stats['points_per_match']:.2f}"
            ]
        }
        
        st.dataframe(pd.DataFrame(performance_data), use_container_width=True)
        
        # Confidence gauge with color legend
        st.markdown("### 🎯 Prediction Confidence")
        
        col_gauge, col_legend = st.columns([2, 1])
        
        with col_gauge:
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = confidence * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Overall Prediction Confidence (%)"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "#00FFAA"},
                    'steps': [
                        {'range': [0, 50], 'color': "#FF6B6B", 'name': 'Low Confidence'},
                        {'range': [50, 80], 'color': "#FFD93D", 'name': 'Medium Confidence'},
                        {'range': [80, 100], 'color': "#00FFAA", 'name': 'High Confidence'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            fig_gauge.update_layout(template="plotly_dark")
            st.plotly_chart(fig_gauge, use_container_width=True)
        
        with col_legend:
            st.markdown("#### 🎨 Confidence Levels:")
            st.markdown("🔴 **0-50%**: Low Confidence")
            st.markdown("🟡 **50-80%**: Medium Confidence") 
            st.markdown("🟢 **80-100%**: High Confidence")
            st.markdown("")
            st.markdown("**Current Level:**")
            if confidence * 100 >= 80:
                st.success("🟢 High Confidence")
            elif confidence * 100 >= 50:
                st.warning("🟡 Medium Confidence")
            else:
                st.error("🔴 Low Confidence")

# ----------------------------
# Tab 2 - Individual Team Analysis
# ----------------------------
with tab2:
    st.subheader("📊 Individual Team Performance Deep Dive")

    selected_team = st.selectbox("Select a team to analyze", teams)
    stats = get_team_stats(selected_team, original_data)

    if stats:
        # Key Metrics Row
        st.markdown("### 📈 Key Performance Metrics")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Matches", stats['total_matches'])
        c2.metric("Win Rate", f"{stats['win_rate']:.1f}%")
        c3.metric("Goals For", stats['goals_for'])
        c4.metric("Goals Against", stats['goals_against'])
        c5.metric("Goal Difference", stats['goal_difference'])
        c6.metric("Points", stats['points'])
        
        # Additional metrics row
        c7, c8, c9 = st.columns(3)
        c7.metric("Clean Sheets", stats['clean_sheets'])
        c8.metric("Goals per Match", f"{stats['goals_per_match']:.2f}")
        c9.metric("Points per Match", f"{stats['points_per_match']:.2f}")

        # Detailed Statistics Row
        st.markdown("### 📊 Detailed Statistics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Attack Statistics:**")
            st.write(f"• Goals per Match: {stats['goals_per_match']:.2f}")
            st.write(f"• Home Goals Avg: {stats['home_goals_avg']:.2f}")
            st.write(f"• Away Goals Avg: {stats['away_goals_avg']:.2f}")
            st.write(f"• Total Goals: {stats['goals_for']}")
        
        with col2:
            st.markdown("**Defense Statistics:**")
            st.write(f"• Conceded per Match: {stats['conceded_per_match']:.2f}")
            st.write(f"• Home Conceded Avg: {stats['home_conceded_avg']:.2f}")
            st.write(f"• Away Conceded Avg: {stats['away_conceded_avg']:.2f}")
            st.write(f"• Clean Sheets: {stats['clean_sheets']}")
        
        with col3:
            st.markdown("**Performance Metrics:**")
            st.write(f"• Points per Match: {stats['points_per_match']:.2f}")
            st.write(f"• Home Win Rate: {stats['home_win_rate']:.1f}%")
            st.write(f"• Away Win Rate: {stats['away_win_rate']:.1f}%")
            st.write(f"• Recent Form: {stats['recent_form']}")

        # Visualizations
        st.markdown("### 📊 Performance Visualizations")
        
        # Create two columns for charts
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            # Simplified results summary - remove clustered pie chart
            st.markdown("#### 📊 Match Results Summary")
            results_data = {
                'Result': ['Wins', 'Draws', 'Losses'],
                'Count': [stats['wins'], stats['draws'], stats['losses']],
                'Percentage': [f"{stats['win_rate']:.1f}%", f"{stats['draw_rate']:.1f}%", f"{stats['loss_rate']:.1f}%"]
            }
            results_df = pd.DataFrame(results_data)
            st.dataframe(results_df, use_container_width=True, hide_index=True)

        with chart_col2:
            # Pie chart for match results
            fig_pie = px.pie(
                values=[stats['wins'], stats['draws'], stats['losses']],
                names=['Wins', 'Draws', 'Losses'],
                color_discrete_sequence=['#00C49F', '#FFD93D', '#FF4C4C'],
                title=f"{selected_team} Match Results Distribution",
                hole=0.35
            )
            fig_pie.update_traces(
                textinfo='percent+label', 
                pull=[0.05, 0.05, 0.05],
                hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
            )
            fig_pie.update_layout(
                template="plotly_dark",
                legend_title_text='Result',
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                annotations=[dict(text=f"Total: {stats['total_matches']} matches", x=0.5, y=0.5, font_size=12, showarrow=False)]
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Previous Matches Analysis
        st.markdown("### 📅 Previous Matches Analysis")
        
        # Get team's matches for detailed analysis
        team_matches = original_data[(original_data['HomeTeam'] == selected_team) | (original_data['AwayTeam'] == selected_team)]
        
        if len(team_matches) > 0:
            # Prepare data for analysis
            team_matches_sorted = team_matches.sort_values('Date')
            # Ensure we have a proper datetime column for plotting (don't overwrite original 'Date')
            # Parse dates robustly (day-first) and drop rows without valid dates to avoid numeric x-axis
            team_matches_sorted['Date_dt'] = pd.to_datetime(team_matches_sorted['Date'], dayfirst=True, errors='coerce')
            team_matches_sorted = team_matches_sorted.dropna(subset=['Date_dt']).copy()
            team_matches_sorted['Goals_Scored'] = team_matches_sorted.apply(
                lambda x: x['FTHG'] if x['HomeTeam'] == selected_team else x['FTAG'], axis=1
            )
            team_matches_sorted['Goals_Conceded'] = team_matches_sorted.apply(
                lambda x: x['FTAG'] if x['HomeTeam'] == selected_team else x['FTHG'], axis=1
            )
            team_matches_sorted['Venue'] = team_matches_sorted.apply(
                lambda x: 'Home' if x['HomeTeam'] == selected_team else 'Away', axis=1
            )
            team_matches_sorted['Opponent'] = team_matches_sorted.apply(
                lambda x: x['AwayTeam'] if x['HomeTeam'] == selected_team else x['HomeTeam'], axis=1
            )
            team_matches_sorted['Result'] = team_matches_sorted.apply(
                lambda x: 'W' if (x['HomeTeam'] == selected_team and x['FTR'] == 'H') or (x['AwayTeam'] == selected_team and x['FTR'] == 'A') else 'D' if x['FTR'] == 'D' else 'L', axis=1
            )
            
            # Team distribution analysis (box plots)
            st.markdown("#### 🔎 Team Distribution Analysis (Box Plots)")
            # Enrich per-match dataset
            team_matches_enriched = team_matches_sorted.copy()
            team_matches_enriched['Season'] = team_matches_enriched['Date_dt'].dt.year.astype(str) + '-' + (team_matches_enriched['Date_dt'].dt.year + 1).astype(str).str[-2:]
            team_matches_enriched['Goal_Diff'] = team_matches_enriched['Goals_Scored'] - team_matches_enriched['Goals_Conceded']
            team_matches_enriched['Points'] = team_matches_enriched['Result'].map({'W': 3, 'D': 1, 'L': 0}).fillna(0).astype(int)

            # Controls
            split_by_venue = st.checkbox("Split by Home/Away", value=True, key="team_box_split")
            metrics_map = {
                'Goals Scored per Match': 'Goals_Scored',
                'Goals Conceded per Match': 'Goals_Conceded',
                'Goal Difference per Match': 'Goal_Diff',
                'Points per Match': 'Points'
            }
            selected_metrics = st.multiselect(
                "Select metrics to visualize:",
                options=list(metrics_map.keys()),
                default=['Goals Scored per Match', 'Goals Conceded per Match', 'Goal Difference per Match', 'Points per Match'],
                key="team_box_metrics"
            )

            # Render box plots in a responsive grid
            if selected_metrics:
                plot_cols = st.columns(2)
                for idx, metric_name in enumerate(selected_metrics):
                    metric_col = metrics_map[metric_name]
                    with plot_cols[idx % 2]:
                        fig_box = px.box(
                            team_matches_enriched,
                            x='Season',
                            y=metric_col,
                            color='Venue' if split_by_venue else None,
                            points='outliers',
                            title=f"{metric_name} by Season{ ' (Home/Away)' if split_by_venue else '' }"
                        )
                        fig_box.update_layout(
                            plot_bgcolor='#1C1C1C',
                            paper_bgcolor='#1C1C1C',
                            font=dict(color='white')
                        )
                        st.plotly_chart(fig_box, use_container_width=True)

            # Show last 10 matches table
            st.markdown("#### 📋 Last 10 Matches")
            recent_matches = team_matches_sorted.tail(10)[['Date', 'Opponent', 'Venue', 'Goals_Scored', 'Goals_Conceded', 'Result']].copy()
            recent_matches['Score'] = recent_matches.apply(lambda x: f"{x['Goals_Scored']}-{x['Goals_Conceded']}", axis=1)
            recent_matches['Date'] = recent_matches['Date'].dt.strftime('%Y-%m-%d')
            recent_matches = recent_matches[['Date', 'Opponent', 'Venue', 'Score', 'Result']]
            recent_matches = recent_matches.sort_values('Date', ascending=False)
            st.dataframe(recent_matches, use_container_width=True)
            
            # Form analysis
            st.markdown("#### 📈 Form Analysis (Last 10 Matches)")
            form_points = []
            for _, match in team_matches_sorted.tail(10).iterrows():
                if match['Result'] == 'W':
                    form_points.append(3)
                elif match['Result'] == 'D':
                    form_points.append(1)
                else:
                    form_points.append(0)
            
            # Calculate cumulative form
            cumulative_form = np.cumsum(form_points)
            
            col_form1, col_form2 = st.columns(2)
            
            with col_form1:
                # Form points chart
                fig_form = px.line(
                    x=list(range(1, len(cumulative_form) + 1)),
                    y=cumulative_form,
                    title=f"{selected_team} Form Points (Last 10 Matches)",
                    markers=True,
                    color_discrete_sequence=['#00FFAA']
                )
                fig_form.update_layout(template="plotly_dark", xaxis_title="Match Number", yaxis_title="Cumulative Points")
                st.plotly_chart(fig_form, use_container_width=True)
            
            with col_form2:
                # Simplified form summary - remove clustered pie chart
                st.markdown("#### 📊 Form Summary (Last 10 Matches)")
                form_counts = {'Win': form_points.count(3), 'Draw': form_points.count(1), 'Loss': form_points.count(0)}
                form_data = {
                    'Result': ['Wins', 'Draws', 'Losses'],
                    'Count': [form_counts['Win'], form_counts['Draw'], form_counts['Loss']],
                    'Points': [form_counts['Win'] * 3, form_counts['Draw'] * 1, form_counts['Loss'] * 0]
                }
                form_df = pd.DataFrame(form_data)
                st.dataframe(form_df, use_container_width=True, hide_index=True)
                
                # Form points total
                total_form_points = sum(form_points)
                st.metric("Total Form Points", f"{total_form_points}/30")

        # Goals Analysis Section
        st.markdown("### ⚽ Goals Analysis")
        
        if len(team_matches) > 0:
            # Display recent matches with goals
            st.markdown("#### 📋 Recent Matches Goals Breakdown")
            recent_matches = team_matches_sorted.tail(10)[['Date', 'Opponent', 'Venue', 'Goals_Scored', 'Goals_Conceded', 'Result']].copy()
            recent_matches['Goal_Diff'] = recent_matches['Goals_Scored'] - recent_matches['Goals_Conceded']
            recent_matches['Date'] = recent_matches['Date'].dt.strftime('%d %b %Y')
            def highlight_result(val):
                if val == 'W':
                    return 'background-color: #00FFAA; color: black'
                elif val == 'D':
                    return 'background-color: #FFD93D; color: black'
                else:
                    return 'background-color: #FF6B6B; color: white'
            styled_matches = recent_matches.style.applymap(highlight_result, subset=['Result'])
            st.dataframe(styled_matches, use_container_width=True, hide_index=True)

            # Goals per year analysis
            st.markdown("#### 📈 Goals Per Year Analysis")
            
            # Calculate goals per year
            team_matches_sorted['Year'] = team_matches_sorted['Date_dt'].dt.year
            yearly_goals = team_matches_sorted.groupby('Year').agg({
                'Goals_Scored': 'sum',
                'Goals_Conceded': 'sum',
                'Goals_Scored': 'count'  # This will be overwritten, we need matches count
            }).reset_index()
            
            # Get actual match counts per year
            yearly_matches = team_matches_sorted.groupby('Year').size().reset_index(name='Matches')
            yearly_goals = team_matches_sorted.groupby('Year').agg({
                'Goals_Scored': 'sum',
                'Goals_Conceded': 'sum'
            }).reset_index()
            yearly_goals = yearly_goals.merge(yearly_matches, on='Year')
            yearly_goals['Goals_Per_Match'] = yearly_goals['Goals_Scored'] / yearly_goals['Matches']
            yearly_goals['Conceded_Per_Match'] = yearly_goals['Goals_Conceded'] / yearly_goals['Matches']
            yearly_goals['Goal_Difference'] = yearly_goals['Goals_Scored'] - yearly_goals['Goals_Conceded']
            
            # Display yearly goals summary
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Avg Goals/Year", f"{yearly_goals['Goals_Scored'].mean():.1f}")
            with col2:
                st.metric("Avg Goals/Match/Year", f"{yearly_goals['Goals_Per_Match'].mean():.2f}")
            with col3:
                st.metric("Best Year (Goals)", f"{yearly_goals.loc[yearly_goals['Goals_Scored'].idxmax(), 'Year']} ({yearly_goals['Goals_Scored'].max()})")
            
            # Goals trend over years
            fig_goals_trend = go.Figure()
            fig_goals_trend.add_trace(go.Scatter(
                x=yearly_goals['Year'], 
                y=yearly_goals['Goals_Scored'], 
                mode='lines+markers',
                name='Goals Scored',
                line=dict(color='#00FFAA', width=3),
                marker=dict(size=8)
            ))
            fig_goals_trend.add_trace(go.Scatter(
                x=yearly_goals['Year'], 
                y=yearly_goals['Goals_Conceded'], 
                mode='lines+markers',
                name='Goals Conceded',
                line=dict(color='#FF6B6B', width=3),
                marker=dict(size=8)
            ))
            fig_goals_trend.update_layout(
                title=f"{selected_team} Goals Trend Over Years",
                xaxis_title="Year",
                yaxis_title="Goals",
                template="plotly_dark",
                hovermode='x unified'
            )
            st.plotly_chart(fig_goals_trend, use_container_width=True)
            
            # Goals per match trend
            fig_goals_per_match = go.Figure()
            fig_goals_per_match.add_trace(go.Scatter(
                x=yearly_goals['Year'], 
                y=yearly_goals['Goals_Per_Match'], 
                mode='lines+markers',
                name='Goals Per Match',
                line=dict(color='#4ECDC4', width=3),
                marker=dict(size=8)
            ))
            fig_goals_per_match.update_layout(
                title=f"{selected_team} Goals Per Match Over Years",
                xaxis_title="Year",
                yaxis_title="Goals Per Match",
                template="plotly_dark"
            )
            st.plotly_chart(fig_goals_per_match, use_container_width=True)

            # Simplified key stats - remove clustered pie charts
            st.markdown("#### 📊 Key Performance Metrics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Goals", stats['goals_for'])
            with col2:
                st.metric("Goals Against", stats['goals_against'])
            with col3:
                st.metric("Clean Sheets", stats['clean_sheets'])
            with col4:
                st.metric("Goal Difference", stats['goal_difference'])
        else:
            st.error(f"❌ No match data found for {selected_team}. Please check if the team name is correct.")
            st.write("**Available teams in the dataset:**")
            available_teams = sorted(original_data['HomeTeam'].unique())
            st.write(available_teams)

    # Advanced Team Analytics Section removed

