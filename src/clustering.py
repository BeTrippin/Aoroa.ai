# src/clustering.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib.gridspec import GridSpecFromSubplotSpec
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def engineer_user_features(df):
    """
    Aggregates transaction-level data into user-level features.
    Matches the logic in task2_try_new.ipynb
    """
    print("[Step] Engineering User Features...")
    
    if not pd.api.types.is_datetime64_any_dtype(df['date']):
        df['date'] = pd.to_datetime(df['date'])

    REFERENCE_DATE = pd.to_datetime('2024-04-30')
    user_features_list = []

    for user_id, user_data in df.groupby('user_id'):
        user_data = user_data.sort_values('date').reset_index(drop=True)
        
        # 1. Monetary
        total_spend = user_data['paid_amount'].sum()
        avg_transaction_value = user_data['paid_amount'].mean()
        
        # 2. Frequency
        num_transactions = len(user_data)
        first_purchase_date = user_data['date'].min()
        last_purchase_date = user_data['date'].max()
        customer_lifetime_days = (last_purchase_date - first_purchase_date).days
        
        if customer_lifetime_days > 0:
            purchase_frequency = num_transactions / (customer_lifetime_days / 30)
        else:
            purchase_frequency = num_transactions 
        
        # 3. Recency
        recency_days = (REFERENCE_DATE - last_purchase_date).days
        
        # 4. Discount Behavior
        transactions_with_discount = (user_data['discount_rate'] > 0).sum()
        pct_transactions_with_discount = transactions_with_discount / num_transactions
        
        discount_transactions = user_data[user_data['discount_rate'] > 0]
        if len(discount_transactions) > 0:
            avg_discount_when_used = discount_transactions['discount_rate'].mean()
        else:
            avg_discount_when_used = 0
            
        # 5. Shopping Mode (App Time)
        standard_mode_count = (user_data['app_time_min'] == 10).sum()
        discount_mode_count = (user_data['app_time_min'] == 15).sum()
        premium_mode_count = (user_data['app_time_min'] == 30).sum()
        
        mode_counts = {10: standard_mode_count, 15: discount_mode_count, 30: premium_mode_count}
        dominant_shopping_mode = max(mode_counts, key=mode_counts.get)
        
        pct_standard_mode = standard_mode_count / num_transactions
        pct_discount_mode = discount_mode_count / num_transactions
        pct_premium_mode = premium_mode_count / num_transactions
        
        # 6. Temporal
        if num_transactions > 1:
            dates = user_data['date'].values
            days_diff = np.diff(dates) / np.timedelta64(1, 'D')
            avg_days_between_purchases = np.mean(days_diff)
        else:
            avg_days_between_purchases = 0

        user_features = {
            'user_id': user_id,
            'total_spend': total_spend,
            'avg_transaction_value': avg_transaction_value,
            'num_transactions': num_transactions,
            'purchase_frequency': purchase_frequency,
            'customer_lifetime_days': customer_lifetime_days,
            'recency_days': recency_days,
            'pct_transactions_with_discount': pct_transactions_with_discount,
            'avg_discount_when_used': avg_discount_when_used,
            'dominant_shopping_mode': dominant_shopping_mode,
            'pct_standard_mode': pct_standard_mode,
            'pct_discount_mode': pct_discount_mode,
            'pct_premium_mode': pct_premium_mode,
            'avg_days_between_purchases': avg_days_between_purchases
        }
        user_features_list.append(user_features)

    user_df = pd.DataFrame(user_features_list)
    user_df = user_df.replace([np.inf, -np.inf], 0).fillna(0)
    
    print(f"[Info] Generated features for {len(user_df)} users.")
    return user_df

def perform_clustering(user_df, output_dir='output'):
    """
    Executes Approach 2: Clustering within each Shopping Mode.
    Matches K values from notebook: 10->3, 15->3, 30->2
    """
    print("[Step] Running Segmentation (Approach 2: Per-Mode Clustering)...")
    
    mode_labels = {10: 'Standard', 15: 'Discount', 30: 'Premium'}
    
    # Exclude non-clustering features
    features_to_exclude = ['user_id', 'dominant_shopping_mode', 'cluster_id', 'segment_label',
                           'pct_standard_mode', 'pct_discount_mode', 'pct_premium_mode']
    
    mode_k_values = {10: 3, 15: 3, 30: 2}
    clustered_dfs = []
    
    for mode, mode_name in mode_labels.items():
        # Select users for this mode
        mode_users = user_df[user_df['dominant_shopping_mode'] == mode].copy()
        
        if mode_users.empty:
            continue
            
        # Select features available in dataframe
        clustering_features = [c for c in user_df.columns if c not in features_to_exclude]
        X = mode_users[clustering_features].values
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # KMeans
        k = mode_k_values[mode]
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        mode_users['cluster_id'] = labels
        mode_users['mode_name'] = mode_name
        
        # Assign Labels (Logic from notebook/report)
        cols_to_mean = ['total_spend', 'num_transactions', 'recency_days', 'purchase_frequency']
        cluster_stats = mode_users.groupby('cluster_id')[cols_to_mean].mean()
        
        cluster_label_map = {}
        for cid, stats in cluster_stats.iterrows():
            if mode == 10: # Standard
                if stats['total_spend'] > 4500000:
                    lbl = "VIP"
                elif stats['recency_days'] > 60:
                    lbl = "At-Risk"
                else:
                    lbl = "Regulars"
            elif mode == 15: # Discount
                if stats['purchase_frequency'] > 6:
                    lbl = "VIP"
                elif stats['recency_days'] < 5:
                    lbl = "Champions"
                else:
                    lbl = "Moderate"
            elif mode == 30: # Premium
                if stats['total_spend'] > 10000000:
                    lbl = "VIP"
                else:
                    lbl = "Moderate"

            cluster_label_map[cid] = f"{mode_name} {lbl}"
            
        mode_users['segment_label'] = mode_users['cluster_id'].map(cluster_label_map)
        clustered_dfs.append(mode_users)
        
    final_df = pd.concat(clustered_dfs).sort_values('user_id')
    
    save_path = os.path.join(output_dir, 'user_segmentation_results.csv')
    final_df.to_csv(save_path, index=False)
    print(f"[Info] Segmentation complete. Results saved to {save_path}")
    
    return final_df

def visualize_clusters(user_df, transaction_df=None, output_dir='output'):
    """
    Generates the comprehensive 'shopping_mode_analysis.png' (6-panel) from the notebook.
    Also generates t-SNE plot.
    """
    print("[Step] Visualizing Clusters (Generating Report Plots)...")
    
    # --- 1. t-SNE Plot (Simple) ---
    features_to_exclude = ['user_id', 'dominant_shopping_mode', 'cluster_id', 'mode_name', 'segment_label',
                           'pct_standard_mode', 'pct_discount_mode', 'pct_premium_mode']
    clustering_cols = [c for c in user_df.columns if c not in features_to_exclude]
    X = user_df[clustering_cols].values
    X_scaled = StandardScaler().fit_transform(X)
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_scaled)
    
    plt.figure(figsize=(12, 8))
    sns.scatterplot(x=X_tsne[:, 0], y=X_tsne[:, 1], hue=user_df['segment_label'], palette='tab20', s=100, alpha=0.8, edgecolor='k')
    plt.title('Customer Segments (t-SNE Visualization)', fontsize=15)
    plt.savefig(os.path.join(output_dir, 'segmentation_tsne.png'))
    plt.close()

    # --- 2. Shopping Mode Analysis (6-Panel Plot from Notebook) ---
    # Need transaction_df to calculate revenue by mode. If not provided, we infer from user_df aggregates (approx)
    # Ideally, pass full transaction_df to this function in main.py.
    
    # Prepare Labels
    mode_labels = {10: 'Standard\n(10min)', 15: 'Discount\n(15min)', 30: 'Premium\n(30min)'}
    mode_labels_short = {10: 'Standard', 15: 'Discount', 30: 'Premium'}
    colors_main = ['#3498db', '#e74c3c', '#2ecc71'] # Blue, Red, Green
    
    fig = plt.figure(figsize=(18, 11))
    
    # Plot 1: Pie Chart
    ax1 = plt.subplot(2, 3, 1)
    mode_counts = user_df['dominant_shopping_mode'].value_counts().sort_index()
    ax1.pie(mode_counts.values, labels=[mode_labels[m] for m in mode_counts.index], 
            autopct='%1.1f%%', startangle=90, colors=colors_main, explode=(0.05, 0.05, 0.05))
    ax1.set_title('User Distribution by Mode\n(% of Total Users)', fontweight='bold')

    # Plot 2: Bar Chart (User Count)
    ax2 = plt.subplot(2, 3, 2)
    bars = ax2.bar(range(len(mode_counts)), mode_counts.values, color=colors_main, edgecolor='k')
    ax2.set_xticks(range(len(mode_counts)))
    ax2.set_xticklabels([mode_labels[m] for m in mode_counts.index])
    ax2.set_title('User Count by Shopping Mode', fontweight='bold')
    ax2.bar_label(bars)

    # Plot 3: Total Revenue (Approximation from User DF)
    ax3 = plt.subplot(2, 3, 3)
    revenue_by_mode = user_df.groupby('dominant_shopping_mode')['total_spend'].sum().sort_index()
    bars = ax3.bar(range(len(revenue_by_mode)), revenue_by_mode.values / 1e6, color=colors_main, edgecolor='k')
    ax3.set_xticks(range(len(revenue_by_mode)))
    ax3.set_xticklabels([mode_labels[m] for m in revenue_by_mode.index])
    ax3.set_ylabel('Total Revenue (Million KRW)')
    ax3.set_title('Total Revenue by Shopping Mode', fontweight='bold')
    ax3.bar_label(bars, fmt='%.0f M')

    # Plot 4: Mode Specialization (0% vs 100%)
    ax4 = plt.subplot(2, 3, 4)
    modes = [10, 15, 30]
    # Check if 'pct_standard_mode' exists
    if 'pct_standard_mode' in user_df.columns:
        never_use = []
        always_use = []
        for m, col in zip(modes, ['pct_standard_mode', 'pct_discount_mode', 'pct_premium_mode']):
            never_use.append((user_df[col] == 0).sum())
            always_use.append((user_df[col] == 1).sum())
        
        x = np.arange(len(modes))
        width = 0.35
        ax4.bar(x - width/2, never_use, width, label='Never Use (0%)', color='#95a5a6', edgecolor='k')
        ax4.bar(x + width/2, always_use, width, label='Always Use (100%)', color=colors_main, edgecolor='k')
        ax4.set_xticks(x)
        ax4.set_xticklabels([mode_labels_short[m] for m in modes])
        ax4.legend()
        ax4.set_title('Mode Specialization Pattern', fontweight='bold')

    # Plot 5: Engagement Metrics (Mini Bars)
    ax5_main = plt.subplot(2, 3, 5)
    ax5_main.axis('off') # Create a container
    mini_gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=ax5_main.get_subplotspec(), wspace=0.4)
    
    metrics = [('purchase_frequency', 'Freq'), ('recency_days', 'Recency'), ('customer_lifetime_days', 'Lifetime')]
    for idx, (metric, title) in enumerate(metrics):
        ax_mini = fig.add_subplot(mini_gs[idx])
        vals = [user_df[user_df['dominant_shopping_mode'] == m][metric].mean() for m in modes]
        ax_mini.bar(range(3), vals, color=colors_main, edgecolor='k')
        ax_mini.set_title(title, fontsize=10)
        ax_mini.set_xticks([]) # Hide ticks for clean look

    # Plot 6: Violin Plot (Spend)
    ax6 = plt.subplot(2, 3, 6)
    violin_data = [user_df[user_df['dominant_shopping_mode'] == m]['total_spend'].values for m in modes]
    parts = ax6.violinplot(violin_data, showmedians=True)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors_main[i])
        pc.set_alpha(0.7)
    ax6.set_xticks(range(1, 4))
    ax6.set_xticklabels([mode_labels_short[m] for m in modes])
    ax6.set_title('Spending Distribution (Violin)', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shopping_mode_analysis.png'))
    plt.close()
    
    print(f"[Info] Plots saved to {output_dir}")