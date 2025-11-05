import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import VotingClassifier
import warnings
warnings.filterwarnings('ignore')

# Load the original dataset with team names
df = pd.read_csv("data/final_dataset.csv")

# Clean the data and fix FTR consistency
df = df.dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR'])
df = df[df['FTHG'] >= 0]  # Remove any invalid goal values
df = df[df['FTAG'] >= 0]

# Fix FTR data consistency - NH means "No Home win" which includes both Away wins and Draws
# We need to determine the actual result based on goals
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

print(f"Dataset loaded with {len(df)} matches")
print(f"FTR distribution: {df['FTR'].value_counts().to_dict()}")

# Create enhanced features
def create_enhanced_features(df):
    """Create enhanced features for better prediction accuracy"""
    df_enhanced = df.copy()
    
    # Convert Date to datetime and extract features
    df_enhanced['Date'] = pd.to_datetime(df_enhanced['Date'], format='%d/%m/%y', errors='coerce')
    df_enhanced['Year'] = df_enhanced['Date'].dt.year
    df_enhanced['Month'] = df_enhanced['Date'].dt.month
    df_enhanced['DayOfWeek'] = df_enhanced['Date'].dt.dayofweek
    
    # Calculate team performance metrics
    team_stats = {}
    for team in df_enhanced['HomeTeam'].unique():
        home_matches = df_enhanced[df_enhanced['HomeTeam'] == team]
        away_matches = df_enhanced[df_enhanced['AwayTeam'] == team]
        
        # Calculate rolling averages for last 5 matches
        home_goals = home_matches['FTHG'].rolling(window=5, min_periods=1).mean()
        away_goals = away_matches['FTAG'].rolling(window=5, min_periods=1).mean()
        home_conceded = home_matches['FTAG'].rolling(window=5, min_periods=1).mean()
        away_conceded = away_matches['FTHG'].rolling(window=5, min_periods=1).mean()
        
        team_stats[team] = {
            'home_goals_avg': home_goals.mean(),
            'away_goals_avg': away_goals.mean(),
            'home_conceded_avg': home_conceded.mean(),
            'away_conceded_avg': away_conceded.mean()
        }
    
    # Add team performance features
    df_enhanced['HomeTeam_GoalsAvg'] = df_enhanced['HomeTeam'].map(lambda x: team_stats.get(x, {}).get('home_goals_avg', 0))
    df_enhanced['AwayTeam_GoalsAvg'] = df_enhanced['AwayTeam'].map(lambda x: team_stats.get(x, {}).get('away_goals_avg', 0))
    df_enhanced['HomeTeam_ConcededAvg'] = df_enhanced['HomeTeam'].map(lambda x: team_stats.get(x, {}).get('home_conceded_avg', 0))
    df_enhanced['AwayTeam_ConcededAvg'] = df_enhanced['AwayTeam'].map(lambda x: team_stats.get(x, {}).get('away_conceded_avg', 0))
    
    # Goal difference features
    df_enhanced['GoalDiff'] = df_enhanced['FTHG'] - df_enhanced['FTAG']
    df_enhanced['TotalGoals'] = df_enhanced['FTHG'] + df_enhanced['FTAG']
    
    # Home advantage feature
    df_enhanced['HomeAdvantage'] = 1  # Always 1 for home team
    
    return df_enhanced

# Create enhanced dataset
df_enhanced = create_enhanced_features(df)

# Prepare features and target
feature_columns = ['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HomeTeam_GoalsAvg', 
                  'AwayTeam_GoalsAvg', 'HomeTeam_ConcededAvg', 'AwayTeam_ConcededAvg',
                  'GoalDiff', 'TotalGoals', 'HomeAdvantage', 'Month', 'DayOfWeek']

X = df_enhanced[feature_columns].copy()
y = df_enhanced['FTR'].copy()

# Handle missing values
X = X.fillna(0)  # Fill NaN values with 0
print(f"Missing values after filling: {X.isnull().sum().sum()}")

# Encode team names to numeric values
le_home = LabelEncoder()
le_away = LabelEncoder()

X['HomeTeam'] = le_home.fit_transform(X['HomeTeam'])
X['AwayTeam'] = le_away.fit_transform(X['AwayTeam'])

# Encode target variable
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)

print(f"Enhanced features shape: {X.shape}")
print(f"Target classes: {le_target.classes_}")
print(f"Class distribution: {np.bincount(y_encoded)}")

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# Train multiple models and create ensemble
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6)
lr_model = LogisticRegression(random_state=42, max_iter=1000)
svm_model = SVC(probability=True, kernel='rbf', C=1.0, gamma='scale', random_state=42)

# Create ensemble model
ensemble_model = VotingClassifier(
    estimators=[
        ('rf', rf_model),
        ('gb', gb_model),
        ('lr', lr_model),
        ('svm', svm_model)
    ],
    voting='soft'
)

# Train ensemble model
ensemble_model.fit(X_train, y_train)

# Evaluate the model
y_pred = ensemble_model.predict(X_test)
y_pred_proba = ensemble_model.predict_proba(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"Ensemble Model Trained - Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

# Cross-validation score
cv_scores = cross_val_score(ensemble_model, X_scaled, y_encoded, cv=5, scoring='accuracy')
print(f"\nCross-validation scores: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*2*100:.2f}%)")

# Save model and encoders
model_data = {
    'model': ensemble_model,
    'scaler': scaler,
    'le_home': le_home,
    'le_away': le_away,
    'le_target': le_target,
    'feature_names': feature_columns,
    'individual_models': {
        'rf': rf_model,
        'gb': gb_model,
        'lr': lr_model,
        'svm': svm_model
    }
}

with open("src/svm_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("\nEnsemble model and encoders saved successfully.")
print(f"Teams in dataset: {len(le_home.classes_)} unique teams")
print("Sample teams:", le_home.classes_[:10])
print(f"Feature importance (Random Forest):")
# Train individual models to get feature importance
rf_individual = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_individual.fit(X_train, y_train)
feature_importance = rf_individual.feature_importances_
for i, (feature, importance) in enumerate(zip(feature_columns, feature_importance)):
    print(f"  {feature}: {importance:.4f}")
