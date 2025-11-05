import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

# ------------------------------------
# Streamlit Page Configuration
# ------------------------------------
st.set_page_config(
    page_title="European Premier League Analysis & Prediction ⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------
# Title and Project Overview
# ------------------------------------
st.title("⚽ European Premier League Analysis & Prediction")
st.markdown("### Advanced Football Analytics & Match Prediction System Using Machine Learning")

st.markdown("""
Welcome to **European Premier League Analysis & Prediction** — a comprehensive machine learning platform designed to analyze 
European football matches, predict outcomes, and provide deep insights into team performance across Europe's elite leagues.  

### 🧠 Project Overview
This advanced analytics platform uses **Support Vector Machine (SVM)** classification and statistical analysis to predict 
football match outcomes based on comprehensive historical data from European Premier Leagues. It demonstrates the complete 
data science pipeline — from data preprocessing and model training to real-time analytics and interactive visualization.

### ⚙️ Features:
1. **🎯 Match Prediction** — Predict European Premier League match outcomes with confidence scores
2. **📊 Team Analysis** — Comprehensive statistics and performance metrics for European clubs
3. **📈 League Insights** — Cross-league analysis and European team rankings
4. **🔍 Interactive Visualizations** — Dynamic charts and graphs for data exploration
5. **🏆 European Focus** — Specialized analysis for European Premier League teams

### 🚀 Key Capabilities:
- **Real-time Predictions** with confidence scores for European matches  
- **Team Statistics** including win rates, goals, form, and European performance  
- **Head-to-Head Analysis** between European Premier League teams  
- **League Overview** with comprehensive European team rankings  
- **Advanced Visualizations** using Plotly for interactive European football analytics  
""")

# ------------------------------------
# Dataset Preview Section
# ------------------------------------
st.markdown("### 📊 Sample Dataset Preview")
sample_data = pd.read_csv("data/final_dataset.csv").head(15)

display_columns = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
if all(col in sample_data.columns for col in display_columns):
    st.dataframe(sample_data[display_columns])
else:
    st.dataframe(sample_data)

# ------------------------------------
# Sample Visualization
# ------------------------------------
st.markdown("### ⚽ Goals Distribution (Sample Visualization)")
fig = px.histogram(
    sample_data,
    x='FTHG',
    color='FTR',
    title="Distribution of Full-Time Home Goals by Match Result",
    nbins=10,
    hover_data=['AwayTeam', 'HomeTeam']
)
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------
# European Premier League Insights
# ------------------------------------
st.markdown("---")
st.header("🏆 European Premier League Insights 2024–25")

st.markdown("""
The **European Premier League (EPL)** represents the highest level of competitive football across Europe’s elite clubs.  
It features teams with world-class players, advanced tactics, and intense rivalries that shape the global football landscape.  

Below is an analytical snapshot of the **2024–25 season**, showcasing team performance metrics, standings, and scoring trends.
""")

# European Premier League Table
league_data = pd.DataFrame({
    "Position": [1, 2, 3, 4, 5, 6],
    "Team": ["Manchester City", "Arsenal", "Liverpool", "Aston Villa", "Tottenham", "Newcastle United"],
    "League": ["Premier League", "Premier League", "Premier League", "Premier League", "Premier League", "Premier League"],
    "Played": [10, 10, 10, 10, 10, 10],
    "Won": [8, 7, 6, 6, 5, 4],
    "Drawn": [1, 2, 3, 2, 3, 4],
    "Lost": [1, 1, 1, 2, 2, 2],
    "GF": [26, 22, 21, 18, 17, 15],
    "GA": [8, 9, 10, 12, 13, 14],
    "GD": [18, 13, 11, 6, 4, 1],
    "Points": [25, 23, 21, 20, 18, 16]
})

st.subheader("📈 Current League Standings (Top 6 Teams)")
st.dataframe(league_data, use_container_width=True)

# ------------------------------------
# League Visualizations
# ------------------------------------
col1, col2 = st.columns(2)

with col1:
    fig_goals = px.bar(
        league_data,
        x="Team",
        y=["GF", "GA"],
        barmode='group',
        title="Goals Scored vs Goals Conceded",
        text_auto=True
    )
    st.plotly_chart(fig_goals, use_container_width=True)

with col2:
    fig_points = px.pie(
        league_data,
        names="Team",
        values="Points",
        title="Points Share Among Top Teams"
    )
    st.plotly_chart(fig_points, use_container_width=True)

# Trend line for points growth (simulate progression)
matchdays = np.arange(1, 11)
trend_data = pd.DataFrame({
    "Matchday": np.tile(matchdays, 6),
    "Points": np.concatenate([
        np.linspace(3, 25, 10),  # Man City
        np.linspace(2, 23, 10),  # Arsenal
        np.linspace(2, 21, 10),  # Liverpool
        np.linspace(2, 20, 10),  # Villa
        np.linspace(1, 18, 10),  # Tottenham
        np.linspace(1, 16, 10)   # Newcastle
    ]),
    "Team": np.repeat(["Manchester City", "Arsenal", "Liverpool", "Aston Villa", "Tottenham", "Newcastle United"], 10)
})

fig_trend = px.line(
    trend_data,
    x="Matchday",
    y="Points",
    color="Team",
    title="🏃 Points Progression Over the Season",
    markers=True
)
st.plotly_chart(fig_trend, use_container_width=True)

# ------------------------------------
# Footer
# ------------------------------------
st.markdown("""
---
#### 🔍 **Ready to explore more?**
Navigate to the **'Prediction and Analysis'** page from the sidebar to:
- 🎯 Make match predictions with your SVM model  
- 📊 Analyze individual team performance and statistics  
- 📈 Explore league-wide insights and rankings  
- 🔍 Dive into interactive visualizations and data exploration  

**Get started by selecting your favorite teams and making predictions!** ⚽
""")
