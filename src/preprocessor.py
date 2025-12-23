# src/preprocessor.py
import pandas as pd

def preprocess_data(df):
    """
    Cleans data and handles missing values based on EDA findings.
    """
    print("[Step] Preprocessing data...")

    # 1. Date Conversion
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    
    # 2. Handling Missing Payment Methods (Logic from your code)
    # Your analysis showed 'Unknown' is a safe fill strategy for now
    if 'payment_method' in df.columns:
        df['payment_method'] = df['payment_method'].fillna('Unknown')

    # 3. Create Time-based Features (Used in your EDA)
    df['month_year'] = df['date'].dt.to_period('M')
    df['day_of_week'] = df['date'].dt.day_name()
    
    # 4. Intra-day Rank Generation
    # (Calculating sequence of transaction within the day)
    if 'date' in df.columns:
        df['intra_day_rank'] = df.groupby('date').cumcount()
        
        # Calculate relative position
        day_counts = df.groupby('date').size().reset_index(name='total_daily_transactions')
        # Merge safely
        if 'total_daily_transactions' not in df.columns:
            df = df.merge(day_counts, on='date', how='left')
            
        df['relative_position'] = df['intra_day_rank'] / (df['total_daily_transactions'] - 1)
        df['dist_from_end'] = df['total_daily_transactions'] - 1 - df['intra_day_rank']

    print(f"[Info] Preprocessing complete. Data shape: {df.shape}")
    return df