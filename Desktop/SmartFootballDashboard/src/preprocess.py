import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df.dropna(inplace=True)
    
    # Fix FTR data consistency - replace 'NH' with 'D' for draws
    if 'FTR' in df.columns:
        df['FTR'] = df['FTR'].replace('NH', 'D')
        print(f"FTR distribution after cleaning: {df['FTR'].value_counts().to_dict()}")
    
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%y', errors='coerce')
        df.dropna(subset=['Date'], inplace=True)
    
    label_encoders = {}
    for col in ['HomeTeam', 'AwayTeam', 'FTR']:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le
    
    return df, label_encoders

if __name__ == "__main__":
    df, encoders = preprocess_data("data/final_dataset.csv")
    df.to_csv("data/cleaned_data.csv", index=False)
    print("✅ Preprocessing complete! Saved to data/cleaned_data.csv")
