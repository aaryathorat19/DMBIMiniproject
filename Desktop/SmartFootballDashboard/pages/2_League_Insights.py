import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="League Insights - SmartFootballDashboard ⚽", layout="wide")

# Custom CSS for enhanced styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #00FFAA, #00CC88);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 30px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1C1C1C, #2C2C2C);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #00FFAA;
        margin: 10px 0;
    }
    .insight-box {
        background: #1C1C1C;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #00FFAA;
        margin: 10px 0;
    }
    .team-highlight {
        color: #00FFAA;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Load and process data
@st.cache_data
def load_and_process_data():
    """Load and process the football dataset with multi-year analysis"""
    df = pd.read_csv("data/final_dataset.csv")
    
    # Convert date column
    df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%y', errors='coerce')
    df = df.dropna(subset=['Date'])
    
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
    
    # Extract year and season information
    df['Year'] = df['Date'].dt.year
    df['Season'] = df['Year'].astype(str) + '-' + (df['Year'] + 1).astype(str).str[-2:]
    
    # Create comprehensive team statistics
    team_stats = []
    team_detailed_stats = {}
    
    for team in df['HomeTeam'].unique():
        if pd.isna(team):
            continue
            
        # Home matches
        home_matches = df[df['HomeTeam'] == team]
        # Away matches  
        away_matches = df[df['AwayTeam'] == team]
        
        # Calculate comprehensive stats
        total_matches = len(home_matches) + len(away_matches)
        if total_matches == 0:
            continue
            
        # Home stats
        home_wins = len(home_matches[home_matches['FTR'] == 'H'])
        home_draws = len(home_matches[home_matches['FTR'] == 'D'])
        home_losses = len(home_matches[home_matches['FTR'] == 'A'])
        home_goals_for = home_matches['FTHG'].sum()
        home_goals_against = home_matches['FTAG'].sum()
        
        # Away stats
        away_wins = len(away_matches[away_matches['FTR'] == 'A'])
        away_draws = len(away_matches[away_matches['FTR'] == 'D'])
        away_losses = len(away_matches[away_matches['FTR'] == 'H'])
        away_goals_for = away_matches['FTAG'].sum()
        away_goals_against = away_matches['FTHG'].sum()
        
        # Total stats
        total_wins = home_wins + away_wins
        total_draws = home_draws + away_draws
        total_losses = home_losses + away_losses
        total_goals_for = home_goals_for + away_goals_for
        total_goals_against = home_goals_against + away_goals_against
        total_points = total_wins * 3 + total_draws
        goal_difference = total_goals_for - total_goals_against
        
        # Calculate rates and averages
        win_rate = (total_wins / total_matches) * 100 if total_matches > 0 else 0
        draw_rate = (total_draws / total_matches) * 100 if total_matches > 0 else 0
        loss_rate = (total_losses / total_matches) * 100 if total_matches > 0 else 0
        goals_per_match = total_goals_for / total_matches if total_matches > 0 else 0
        conceded_per_match = total_goals_against / total_matches if total_matches > 0 else 0
        points_per_match = total_points / total_matches if total_matches > 0 else 0
        
        # Years active
        years_active = sorted(df[df['HomeTeam'] == team]['Year'].unique().tolist() + 
                            df[df['AwayTeam'] == team]['Year'].unique().tolist())
        
        # Additional detailed statistics
        home_win_rate = (home_wins / len(home_matches)) * 100 if len(home_matches) > 0 else 0
        away_win_rate = (away_wins / len(away_matches)) * 100 if len(away_matches) > 0 else 0
        
        # Clean sheets (matches where team didn't concede)
        home_clean_sheets = len(home_matches[home_matches['FTAG'] == 0])
        away_clean_sheets = len(away_matches[away_matches['FTHG'] == 0])
        total_clean_sheets = home_clean_sheets + away_clean_sheets
        
        # High scoring matches (3+ goals)
        home_high_scoring = len(home_matches[home_matches['FTHG'] >= 3])
        away_high_scoring = len(away_matches[away_matches['FTAG'] >= 3])
        total_high_scoring = home_high_scoring + away_high_scoring
        
        # Big wins (3+ goal difference)
        home_big_wins = len(home_matches[(home_matches['FTHG'] - home_matches['FTAG']) >= 3])
        away_big_wins = len(away_matches[(away_matches['FTAG'] - away_matches['FTHG']) >= 3])
        total_big_wins = home_big_wins + away_big_wins
        
        # Performance by year
        yearly_performance = {}
        for year in years_active:
            year_home = home_matches[home_matches['Year'] == year]
            year_away = away_matches[away_matches['Year'] == year]
            
            year_wins = len(year_home[year_home['FTR'] == 'H']) + len(year_away[year_away['FTR'] == 'A'])
            year_draws = len(year_home[year_home['FTR'] == 'D']) + len(year_away[year_away['FTR'] == 'D'])
            year_losses = len(year_home[year_home['FTR'] == 'A']) + len(year_away[year_away['FTR'] == 'H'])
            year_matches = len(year_home) + len(year_away)
            
            if year_matches > 0:
                yearly_performance[year] = {
                    'matches': year_matches,
                    'wins': year_wins,
                    'draws': year_draws,
                    'losses': year_losses,
                    'points': year_wins * 3 + year_draws,
                    'win_rate': (year_wins / year_matches) * 100,
                    'goals_for': year_home['FTHG'].sum() + year_away['FTAG'].sum(),
                    'goals_against': year_home['FTAG'].sum() + year_away['FTHG'].sum()
                }
        
        team_stats.append({
            'Team': team,
            'Total_Matches': total_matches,
            'Wins': total_wins,
            'Draws': total_draws,
            'Losses': total_losses,
            'Goals_For': total_goals_for,
            'Goals_Against': total_goals_against,
            'Goal_Difference': goal_difference,
            'Points': total_points,
            'Win_Rate': win_rate,
            'Draw_Rate': draw_rate,
            'Loss_Rate': loss_rate,
            'Goals_Per_Match': goals_per_match,
            'Conceded_Per_Match': conceded_per_match,
            'Points_Per_Match': points_per_match,
            'Years_Active': len(set(years_active)),
            'First_Year': min(years_active) if years_active else None,
            'Last_Year': max(years_active) if years_active else None,
            'Home_Wins': home_wins,
            'Away_Wins': away_wins,
            'Home_Goals_For': home_goals_for,
            'Away_Goals_For': away_goals_for,
            'Home_Win_Rate': home_win_rate,
            'Away_Win_Rate': away_win_rate,
            'Clean_Sheets': total_clean_sheets,
            'High_Scoring_Matches': total_high_scoring,
            'Big_Wins': total_big_wins,
            'Clean_Sheet_Rate': (total_clean_sheets / total_matches) * 100 if total_matches > 0 else 0,
            'High_Scoring_Rate': (total_high_scoring / total_matches) * 100 if total_matches > 0 else 0
        })
        
        # Store detailed team data for individual analysis
        team_detailed_stats[team] = {
            'basic_stats': {
                'total_matches': total_matches,
                'wins': total_wins,
                'draws': total_draws,
                'losses': total_losses,
                'goals_for': total_goals_for,
                'goals_against': total_goals_against,
                'points': total_points,
                'win_rate': win_rate
            },
            'home_away_breakdown': {
                'home_matches': len(home_matches),
                'away_matches': len(away_matches),
                'home_wins': home_wins,
                'away_wins': away_wins,
                'home_win_rate': home_win_rate,
                'away_win_rate': away_win_rate
            },
            'performance_metrics': {
                'clean_sheets': total_clean_sheets,
                'high_scoring_matches': total_high_scoring,
                'big_wins': total_big_wins,
                'clean_sheet_rate': (total_clean_sheets / total_matches) * 100 if total_matches > 0 else 0
            },
            'yearly_performance': yearly_performance,
            'years_active': years_active
        }
    
    return df, pd.DataFrame(team_stats), team_detailed_stats

# Load data
df, team_stats_df, team_detailed_stats = load_and_process_data()

# Main header
st.markdown("""
<div class="main-header">
    <h1>🏆 European Premier League - Comprehensive Multi-Year Insights</h1>
    <p>Complete statistical analysis across all seasons with advanced visualizations</p>
</div>
""", unsafe_allow_html=True)

# Overview metrics
st.markdown("### 📊 Dataset Overview")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Matches", f"{len(df):,}")
with col2:
    st.metric("Teams Analyzed", f"{len(team_stats_df):,}")
with col3:
    st.metric("Years Covered", f"{df['Year'].nunique()}")
with col4:
    st.metric("Date Range", f"{df['Date'].min().year}-{df['Date'].max().year}")

# Sort team stats by points
team_stats_df = team_stats_df.sort_values('Points', ascending=False).reset_index(drop=True)
team_stats_df.index += 1

# Top Performing Teams Section
st.markdown("### 🏆 Top Performing Teams (All-Time)")

# Create tabs for different views
tab1, tab2, tab3, tab4 = st.tabs(["📋 League Table", "⚽ Top Scorers", "🛡️ Best Defense", "📈 Performance Trends"])

with tab1:
    st.markdown("#### 🏆 All-Time League Table")
    
    # Display top 20 teams
    display_df = team_stats_df.head(20)[['Team', 'Total_Matches', 'Wins', 'Draws', 'Losses', 
                                        'Goals_For', 'Goals_Against', 'Goal_Difference', 
                                        'Points', 'Win_Rate', 'Points_Per_Match']].copy()
    
    # Format the display
    display_df['Win_Rate'] = display_df['Win_Rate'].round(1)
    display_df['Points_Per_Match'] = display_df['Points_Per_Match'].round(2)
    
    st.dataframe(display_df, use_container_width=True)

with tab2:
    st.markdown("#### ⚽ Top Scoring Teams")
    
    # Top 10 scoring teams
    top_scorers = team_stats_df.nlargest(10, 'Goals_For')[['Team', 'Goals_For', 'Goals_Per_Match', 'Total_Matches']]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.dataframe(top_scorers, use_container_width=True)
    
    with col2:
        # Goals per match bar chart
        fig_goals = px.bar(top_scorers, x='Team', y='Goals_Per_Match', 
                          title="Goals Per Match (Top 10 Teams)",
                          color='Goals_Per_Match',
                          color_continuous_scale='Viridis')
        fig_goals.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white'),
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig_goals, use_container_width=True)

with tab3:
    st.markdown("#### 🛡️ Best Defensive Teams")
    
    # Best defensive teams (least goals conceded)
    best_defense = team_stats_df.nsmallest(10, 'Goals_Against')[['Team', 'Goals_Against', 'Conceded_Per_Match', 'Total_Matches']]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.dataframe(best_defense, use_container_width=True)
    
    with col2:
        # Goals conceded per match
        fig_defense = px.bar(best_defense, x='Team', y='Conceded_Per_Match',
                            title="Goals Conceded Per Match (Best Defense)",
                            color='Conceded_Per_Match',
                            color_continuous_scale='Reds_r')
        fig_defense.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white'),
            xaxis_tickangle=-45
        )
    st.plotly_chart(fig_defense, use_container_width=True)

with tab4:
    st.markdown("#### 📈 Performance Trends")
    
    # Goals vs Points correlation
    fig_correlation = px.scatter(team_stats_df, x='Goals_For', y='Points', 
                               size='Total_Matches', color='Win_Rate',
                               hover_data=['Team', 'Goal_Difference', 'Goals_Per_Match'],
                               title="Goals Scored vs Points (Bubble = Total Matches, Color = Win Rate)",
                               color_continuous_scale='Viridis')
    fig_correlation.update_layout(
        plot_bgcolor='#1C1C1C',
        paper_bgcolor='#1C1C1C',
        font=dict(color='white')
    )
    st.plotly_chart(fig_correlation, use_container_width=True)

# Advanced Visualizations Section
st.markdown("### 📊 Advanced Performance Analytics")

# Create visualization tabs
viz_tab1, viz_tab2, viz_tab3, viz_tab4 = st.tabs(["📈 Histograms", "🔍 Scatter Plots", "🥧 Pie Charts", "📊 Performance Tables"])

with viz_tab1:
    st.markdown("#### 📈 Performance Distribution Histograms")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Goals distribution histogram
        fig_goals_hist = px.histogram(team_stats_df, x='Goals_For', nbins=20,
                                     title="Distribution of Total Goals Scored",
                                     color_discrete_sequence=['#00FFAA'])
        fig_goals_hist.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white')
        )
        st.plotly_chart(fig_goals_hist, use_container_width=True)
    
    with col2:
        # Win rate distribution
        fig_winrate_hist = px.histogram(team_stats_df, x='Win_Rate', nbins=20,
                                       title="Distribution of Win Rates",
                                       color_discrete_sequence=['#FF6B6B'])
        fig_winrate_hist.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white')
        )
        st.plotly_chart(fig_winrate_hist, use_container_width=True)
    
    # Points distribution
    fig_points_hist = px.histogram(team_stats_df, x='Points', nbins=25,
                                  title="Distribution of Total Points",
                                  color_discrete_sequence=['#4ECDC4'])
    fig_points_hist.update_layout(
        plot_bgcolor='#1C1C1C',
        paper_bgcolor='#1C1C1C',
        font=dict(color='white')
    )
    st.plotly_chart(fig_points_hist, use_container_width=True)

with viz_tab2:
    st.markdown("#### 🔍 Performance Correlation Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Goals vs Goal Difference
        fig_goals_gd = px.scatter(team_stats_df, x='Goals_For', y='Goal_Difference',
                                 color='Win_Rate', size='Total_Matches',
                                 title="Goals For vs Goal Difference",
                                 hover_data=['Team', 'Points'])
        fig_goals_gd.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white')
        )
        st.plotly_chart(fig_goals_gd, use_container_width=True)
    
    with col2:
        # Win Rate vs Points Per Match
        fig_winrate_ppm = px.scatter(team_stats_df, x='Win_Rate', y='Points_Per_Match',
                                    color='Goals_For', size='Total_Matches',
                                    title="Win Rate vs Points Per Match",
                                    hover_data=['Team', 'Goal_Difference'])
        fig_winrate_ppm.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white')
        )
        st.plotly_chart(fig_winrate_ppm, use_container_width=True)
    
    # Goals For vs Goals Against
    fig_goals_balance = px.scatter(team_stats_df, x='Goals_For', y='Goals_Against',
                                  color='Win_Rate', size='Points',
                                  title="Goals For vs Goals Against (Attack vs Defense Balance)",
                                  hover_data=['Team', 'Goal_Difference'])
    fig_goals_balance.update_layout(
        plot_bgcolor='#1C1C1C',
        paper_bgcolor='#1C1C1C',
        font=dict(color='white')
    )
    st.plotly_chart(fig_goals_balance, use_container_width=True)

with viz_tab3:
    st.markdown("#### 🥧 Performance Distribution Pie Charts")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Top 10 teams by points
        top_10_teams = team_stats_df.head(10)
        other_teams_points = team_stats_df.iloc[10:]['Points'].sum()
        
        pie_data = top_10_teams[['Team', 'Points']].copy()
        pie_data.loc[len(pie_data)] = ['Other Teams', other_teams_points]
        
        fig_pie_points = px.pie(pie_data, values='Points', names='Team',
                               title="Points Distribution (Top 10 Teams vs Others)")
        fig_pie_points.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white')
        )
        st.plotly_chart(fig_pie_points, use_container_width=True)
    
    with col2:
        # Win/Loss/Draw distribution for top teams
        top_5_teams = team_stats_df.head(5)
        
        # Create win/loss/draw data
        result_data = []
        for _, team in top_5_teams.iterrows():
            result_data.extend([
                {'Team': team['Team'], 'Result': 'Wins', 'Count': team['Wins']},
                {'Team': team['Team'], 'Result': 'Draws', 'Count': team['Draws']},
                {'Team': team['Team'], 'Result': 'Losses', 'Count': team['Losses']}
            ])
        
        result_df = pd.DataFrame(result_data)
        
        fig_pie_results = px.pie(result_df, values='Count', names='Result',
                                title="Win/Draw/Loss Distribution (Top 5 Teams)",
                                color_discrete_sequence=['#00FFAA', '#FFD700', '#FF6B6B'])
        fig_pie_results.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white')
        )
        st.plotly_chart(fig_pie_results, use_container_width=True)

with viz_tab4:
    st.markdown("#### 📊 Comprehensive Performance Tables")
    
    # Performance tiers
    st.markdown("##### 🏆 Performance Tiers")
    
    # Define tiers based on win rate
    def get_tier(win_rate):
        if win_rate >= 60:
            return "Elite"
        elif win_rate >= 45:
            return "Top Tier"
        elif win_rate >= 35:
            return "Mid Tier"
        elif win_rate >= 25:
            return "Lower Tier"
        else:
            return "Struggling"
    
    team_stats_df['Tier'] = team_stats_df['Win_Rate'].apply(get_tier)
    
    # Tier distribution
    tier_counts = team_stats_df['Tier'].value_counts()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Tier Distribution:**")
        for tier, count in tier_counts.items():
            st.write(f"• **{tier}**: {count} teams")
    
    with col2:
        # Tier pie chart
        fig_tier_pie = px.pie(values=tier_counts.values, names=tier_counts.index,
                             title="Team Performance Tiers",
                             color_discrete_sequence=['#00FFAA', '#4ECDC4', '#FFD700', '#FF6B6B', '#FF8E8E'])
        fig_tier_pie.update_layout(
            plot_bgcolor='#1C1C1C',
            paper_bgcolor='#1C1C1C',
            font=dict(color='white')
        )
        st.plotly_chart(fig_tier_pie, use_container_width=True)
    
    # Detailed performance table by tier
    st.markdown("##### 📋 Performance by Tier")
    
    for tier in ['Elite', 'Top Tier', 'Mid Tier', 'Lower Tier', 'Struggling']:
        tier_teams = team_stats_df[team_stats_df['Tier'] == tier]
        if len(tier_teams) > 0:
            st.markdown(f"**{tier} Teams ({len(tier_teams)} teams):**")
            display_tier = tier_teams[['Team', 'Win_Rate', 'Points', 'Goals_For', 'Goal_Difference']].copy()
            display_tier['Win_Rate'] = display_tier['Win_Rate'].round(1)
            st.dataframe(display_tier, use_container_width=True)

# Year-over-Year Analysis
st.markdown("### 📅 Year-over-Year Performance Analysis")

# Create year analysis
year_stats = []
for year in sorted(df['Year'].unique()):
    year_data = df[df['Year'] == year]
    
    # Calculate year statistics
    total_matches = len(year_data)
    total_goals = year_data['FTHG'].sum() + year_data['FTAG'].sum()
    avg_goals_per_match = total_goals / total_matches if total_matches > 0 else 0
    
    # Home vs Away wins
    home_wins = len(year_data[year_data['FTR'] == 'H'])
    away_wins = len(year_data[year_data['FTR'] == 'A'])
    draws = len(year_data[year_data['FTR'] == 'D'])
    
    year_stats.append({
        'Year': year,
        'Total_Matches': total_matches,
        'Total_Goals': total_goals,
        'Avg_Goals_Per_Match': avg_goals_per_match,
        'Home_Wins': home_wins,
        'Away_Wins': away_wins,
        'Draws': draws,
        'Home_Win_Rate': (home_wins / total_matches) * 100 if total_matches > 0 else 0
    })

year_df = pd.DataFrame(year_stats)

col1, col2 = st.columns(2)

with col1:
    # Goals per match over years
    fig_goals_trend = px.line(year_df, x='Year', y='Avg_Goals_Per_Match',
                             title="Average Goals Per Match by Year",
                             markers=True)
    fig_goals_trend.update_layout(
        plot_bgcolor='#1C1C1C',
        paper_bgcolor='#1C1C1C',
        font=dict(color='white')
    )
    st.plotly_chart(fig_goals_trend, use_container_width=True)

with col2:
    # Home win rate over years
    fig_home_trend = px.line(year_df, x='Year', y='Home_Win_Rate',
                            title="Home Win Rate by Year",
                            markers=True)
    fig_home_trend.update_layout(
        plot_bgcolor='#1C1C1C',
        paper_bgcolor='#1C1C1C',
        font=dict(color='white')
    )
    st.plotly_chart(fig_home_trend, use_container_width=True)

# Team Performance Radar Chart
st.markdown("### 🕸️ Top Teams Performance Radar")

# Select top 5 teams for radar chart
top_5_teams = team_stats_df.head(5)

fig_radar = go.Figure()

for _, team in top_5_teams.iterrows():
    fig_radar.add_trace(go.Scatterpolar(
        r=[
            team['Win_Rate'],
            team['Goals_Per_Match'] * 10,  # Scale for visibility
            team['Points_Per_Match'] * 10,  # Scale for visibility
            (100 - team['Conceded_Per_Match'] * 10),  # Invert so higher is better
            team['Goal_Difference'] / 10  # Scale for visibility
        ],
        theta=['Win Rate', 'Goals/Match', 'Points/Match', 'Defense Rating', 'Goal Diff'],
        fill='toself',
        name=team['Team']
    ))

fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(visible=True, range=[0, 100])
    ),
    showlegend=True,
    title="Top 5 Teams Performance Radar Chart",
    plot_bgcolor='#1C1C1C',
    paper_bgcolor='#1C1C1C',
    font=dict(color='white')
)

st.plotly_chart(fig_radar, use_container_width=True)

# League-wide Performance Analysis removed

# League Performance by Tier Heatmap removed

# League Performance Distribution removed

# Key Insights Summary
st.markdown("### 🧠 Key Insights & Analysis")

insights_col1, insights_col2 = st.columns(2)

with insights_col1:
    st.markdown("""
    <div class="insight-box">
        <h4>🏆 Top Performers</h4>
        <p><span class="team-highlight">{} ({})</span> leads with {} points and {}% win rate</p>
        <p><span class="team-highlight">{} ({})</span> is the highest scorer with {} goals</p>
        <p><span class="team-highlight">{} ({})</span> has the best defense with {} goals conceded</p>
    </div>
    """.format(
        team_stats_df.iloc[0]['Team'], team_stats_df.iloc[0]['Points'],
        team_stats_df.iloc[0]['Points'], team_stats_df.iloc[0]['Win_Rate'],
        team_stats_df.iloc[0]['Team'], team_stats_df.iloc[0]['Goals_For'],
        team_stats_df.iloc[0]['Goals_For'],
        team_stats_df.iloc[0]['Team'], team_stats_df.iloc[0]['Goals_Against'],
        team_stats_df.iloc[0]['Goals_Against']
    ), unsafe_allow_html=True)

with insights_col2:
    st.markdown("""
    <div class="insight-box">
        <h4>📊 Performance Trends</h4>
        <p>• Average goals per match: <span class="team-highlight">{:.2f}</span></p>
        <p>• Highest win rate: <span class="team-highlight">{:.1f}%</span></p>
        <p>• Most active team: <span class="team-highlight">{}</span> ({} matches)</p>
        <p>• Best goal difference: <span class="team-highlight">{}</span></p>
    </div>
    """.format(
        team_stats_df['Goals_Per_Match'].mean(),
        team_stats_df['Win_Rate'].max(),
        team_stats_df.loc[team_stats_df['Total_Matches'].idxmax(), 'Team'],
        team_stats_df['Total_Matches'].max(),
        team_stats_df['Goal_Difference'].max()
    ), unsafe_allow_html=True)

# Final summary
st.markdown("""
---
### 🎯 League Analysis Summary

This comprehensive multi-year analysis reveals the complete performance landscape of the European Premier League across all 19 seasons. The league-wide data shows:

- **Elite Performance**: Teams with win rates above 60% demonstrate consistent excellence across multiple seasons
- **Balanced Attack**: Strong correlation between goals scored and points earned throughout the league
- **Defensive Strength**: Teams with low goals conceded per match show better overall performance
- **Historical Trends**: League-wide performance patterns that evolve over multiple seasons
- **Competitive Balance**: Clear performance tiers emerging from the 19-year dataset

The visualizations provide deep insights into league-wide trends, competitive balance, and performance patterns, enabling comprehensive understanding of European football dynamics across all seasons.
""")