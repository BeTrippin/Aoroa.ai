# src/eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(df, output_dir='output'):
    """
    Executes the exploratory data analysis and saves plots.
    """
    print("[Step] Performing Exploratory Data Analysis (EDA)...")
    
    # Ensure output directory for plots exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # --- 1. Basic Checks ---
    print(f'Data Shape: {df.shape}')
    
    duplicates = df[df.duplicated(subset=['user_id', 'date'], keep=False)]
    if not duplicates.empty:
        print(f"[Info] Found {len(duplicates)} duplicate entries (user_id + date).")

    # Discount stats
    no_discount = len(df.loc[df['discount_rate'] == 0])
    has_discount = len(df.loc[df['discount_rate'] > 0])
    print(f'Transactions without discount: {no_discount}')
    print(f'Transactions with discount: {has_discount}')

    # --- 2. Missing Value Analysis ---
    # Create temporary flag for analysis
    df['is_payment_missing'] = df['payment_method'] == 'Unknown' # Since we filled it in preprocessor
    
    missing_by_month = df[df['is_payment_missing']].groupby('month_year').size()
    
    # Plot: Missingness over time
    plt.figure(figsize=(12, 6))
    missing_by_month.plot(kind='bar', color='salmon')
    plt.title('Count of Missing Payment Methods by Month')
    plt.ylabel('Missing Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/missing_payment_over_time.png')
    plt.close()

    # Compare Metrics (Missing vs Known)
    comparison = df.groupby('is_payment_missing').agg({
        'paid_amount': ['mean', 'median', 'std', 'count'],
        'discount_rate': ['mean', 'median'],
        'app_time_min': ['mean', 'median']
    })
    print("\nComparison of metrics (Known vs. Missing):")
    print(comparison)

    # Plot: Average Paid Amount Comparison
    plt.figure(figsize=(8, 5))
    comparison['paid_amount']['mean'].plot(kind='bar', color=['skyblue', 'orange'])
    plt.title('Average Paid Amount: Known (False) vs. Missing (True)')
    plt.xticks([0, 1], ['Known', 'Missing'], rotation=0)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/avg_paid_missing_vs_known.png')
    plt.close()

    # --- 3. Temporal Analysis (Day of Week) ---
    missing_by_day = df[df['is_payment_missing']].groupby('day_of_week').size()
    total_by_day = df.groupby('day_of_week').size()
    missing_rate_day = (missing_by_day / total_by_day) * 100
    
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    plt.figure(figsize=(10, 5))
    missing_rate_day.reindex(day_order).plot(kind='bar', color='orchid')
    plt.title('Missing Payment Method Rate (%) by Day of Week')
    plt.ylabel('Percentage Missing (%)')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/missing_rate_day.png')
    plt.close()

    # --- 4. Sequence/Rank Analysis ---
    # Analyze the rank of missing values
    missing_ranks = df[df['is_payment_missing']]['intra_day_rank']
    known_ranks = df[~df['is_payment_missing']]['intra_day_rank']

    # Visualization: Relative Position
    plt.figure(figsize=(10, 5))
    plt.hist(df[~df['is_payment_missing']]['relative_position'], bins=50, alpha=0.5, label='Known', density=True, color='blue')
    plt.hist(df[df['is_payment_missing']]['relative_position'], bins=50, alpha=0.5, label='Missing', density=True, color='red')
    plt.title('Distribution of Relative Position within Day (0=Start, 1=End)')
    plt.xlabel('Relative Position')
    plt.legend()
    plt.savefig(f'{output_dir}/missing_sequence_relative.png')
    plt.close()

    # --- 5. Payment Method & Revenue Analysis ---
    payment_stats = df.groupby('payment_method').agg(
        total_revenue=('paid_amount', 'sum'),
        transaction_count=('paid_amount', 'count'),
        avg_paid_amount=('paid_amount', 'mean')
    ).sort_values(by='total_revenue', ascending=False).reset_index()

    plt.figure(figsize=(10, 6))
    sns.barplot(data=payment_stats, x='payment_method', y='total_revenue', palette='viridis')
    plt.title('Total Revenue (KRW) by Payment Method')
    plt.savefig(f'{output_dir}/revenue_by_payment.png')
    plt.close()

    # --- 6. Engagement Analysis ---
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x='app_time_min', y='paid_amount', errorbar='sd', marker='o')
    plt.title('App Engagement Time vs. Paid Amount')
    plt.savefig(f'{output_dir}/engagement_vs_spend_line.png')
    plt.close()

    print("[Info] EDA completed. Plots saved to output directory.")