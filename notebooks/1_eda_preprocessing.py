
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set plot style
sns.set(style="whitegrid")

# Define dataset path
DATA_PATH = r"c:\Users\Uday\OneDrive\Documents\shodh\accepted_2007_to_2018Q4.csv"
OUTPUT_DIR = r"c:\Users\Uday\OneDrive\Documents\shodh\lending_club_project\data"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_data(path):
    print(f"Loading data from {path}...")
    # Loading specific columns to save memory if needed, but for EDA we start broad
    # For this exercise, we'll load a sample if the file is too huge, or full if possible.
    # The file is large, so let's load relevant columns to start with to avoid OOM on standard machines
    # if we were just exploring. But the prompt says "train on a substantial portion".
    # Let's try loading the whole thing but be mindful.
    
    # Columns that are likely relevant based on domain knowledge
    use_cols = [
        'loan_amnt', 'term', 'int_rate', 'installment', 'grade', 'sub_grade',
        'emp_title', 'emp_length', 'home_ownership', 'annual_inc', 'verification_status',
        'issue_d', 'loan_status', 'purpose', 'title', 'dti', 'earliest_cr_line',
        'open_acc', 'pub_rec', 'revol_bal', 'revol_util', 'total_acc',
        'initial_list_status', 'application_type', 'mort_acc', 'pub_rec_bankruptcies'
    ]
    
    try:
        df = pd.read_csv(path, usecols=use_cols)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except ValueError as e:
        print(f"Error loading specific columns: {e}. Loading all columns...")
        df = pd.read_csv(path)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df

def initial_analysis(df):
    print("\n--- Initial Analysis ---")
    print(df.info())
    print("\nMissing Values:\n", df.isnull().sum().sort_values(ascending=False).head(10))
    print("\nLoan Status Distribution:\n", df['loan_status'].value_counts())

def preprocess_target(df):
    print("\n--- Preprocessing Target ---")
    # We only care about "Fully Paid" vs "Default/Charged Off"
    # Filter out "Current" or other statuses that aren't terminal
    target_statuses = ['Fully Paid', 'Charged Off', 'Default']
    df = df[df['loan_status'].isin(target_statuses)].copy()
    
    # Map to binary: 0 = Fully Paid, 1 = Default/Charged Off
    status_map = {'Fully Paid': 0, 'Charged Off': 1, 'Default': 1}
    df['target'] = df['loan_status'].map(status_map)
    
    print("Filtered data shape:", df.shape)
    print("Target distribution:\n", df['target'].value_counts(normalize=True))
    return df

def feature_engineering(df):
    print("\n--- Feature Engineering ---")
    
    # Convert term to numeric
    df['term'] = df['term'].apply(lambda x: int(x.split()[0]) if isinstance(x, str) else x)
    
    # Emp length to numeric
    def parse_emp_length(x):
        if pd.isna(x): return np.nan
        if '<' in x: return 0
        if '+' in x: return 10
        return int(x.split()[0])
    
    df['emp_length_num'] = df['emp_length'].apply(parse_emp_length)
    
    # Handle missing values for numeric features (simple imputation for baseline)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
            
    # Parse revol_util (remove % and convert to float)
    df['revol_util'] = df['revol_util'].astype(str).str.rstrip('%').astype(float)
    
    # Categorical features
    cat_cols = ['grade', 'home_ownership', 'verification_status', 'purpose', 'application_type']
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    
    # Drop original columns that were processed or not needed for model
    # Added sub_grade, initial_list_status to drop
    drop_cols = ['emp_title', 'emp_length', 'issue_d', 'title', 'earliest_cr_line', 'loan_status', 'sub_grade', 'initial_list_status']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # Drop any remaining object columns to be safe
    obj_cols = df.select_dtypes(include=['object']).columns
    if len(obj_cols) > 0:
        print(f"Dropping remaining object columns: {obj_cols}")
        df = df.drop(columns=obj_cols)
        
    # Scale numeric features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    
    # Keep original for RL rewards
    df['loan_amnt_orig'] = df['loan_amnt']
    df['int_rate_orig'] = df['int_rate']
    
    # Scale features (excluding target and _orig columns)
    feature_cols = [c for c in df.columns if c not in ['target', 'loan_amnt_orig', 'int_rate_orig']]
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    print("Feature engineering complete. Final shape:", df.shape)
    return df

def save_data(df):
    print("\n--- Saving Processed Data ---")
    # Split into train/test
    from sklearn.model_selection import train_test_split
    
    # Sample if too large for quick iteration, but prompt asks for substantial portion.
    # We'll save the full processed version.
    
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['target'])
    
    train_path = os.path.join(OUTPUT_DIR, 'train.csv')
    test_path = os.path.join(OUTPUT_DIR, 'test.csv')
    
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    
    print(f"Train set saved to {train_path} ({train.shape})")
    print(f"Test set saved to {test_path} ({test.shape})")

if __name__ == "__main__":
    df = load_data(DATA_PATH)
    initial_analysis(df)
    df = preprocess_target(df)
    df = feature_engineering(df)
    save_data(df)
