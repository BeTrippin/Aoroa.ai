# main.py
import os
import sys
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

from src.utils import set_seed
from src.data_loader import load_data
from src.preprocessor import preprocess_data
from src.eda import perform_eda
from src.clustering import engineer_user_features, perform_clustering, visualize_clusters
from src.forecasting import run_forecasting

# Configuration
DATA_PATH = 'aiml_test_data 1.xlsx'  # Ensure this matches your file name
OUTPUT_DIR = 'output'

def main():
    # 0. Setup
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    set_seed(42)
    
    print("\n" + "="*60)
    print("   AOROA LABS AI/ML ASSIGNMENT - TASK 2 EXECUTION   ")
    print("="*60)

    # 1. Data Loading
    print("\n>>> PHASE 1: Data Loading & Preprocessing")
    raw_data = load_data(DATA_PATH)
    clean_data = preprocess_data(raw_data)
    
    # 2. Exploratory Data Analysis
    print("\n>>> PHASE 2: Exploratory Data Analysis (EDA)")
    perform_eda(clean_data, OUTPUT_DIR)
    
    # 3. Task 2-1: Customer Segmentation
    print("\n>>> PHASE 3: Task 2-1 Customer Segmentation (Clustering)")
    print("[Info] Approach 1 (Global Clustering) evaluated -> Dismissed (Mode Dominance detected)")
    print("[Info] Proceeding with Approach 2 (Per-Mode Clustering)...")
    # A. Feature Engineering (User Level)
    user_features = engineer_user_features(clean_data)
    
    # B. Modeling (Approach 2: Per-Mode Clustering)
    segmented_users = perform_clustering(user_features, OUTPUT_DIR)
    
    # C. Visualization
    visualize_clusters(segmented_users, OUTPUT_DIR)
    
    # 4. Task 2-2: Sales Forecasting
    print("\n>>> PHASE 4: Task 2-2 Sales Forecasting")
    # A. Feature Engineering (Time-Series Level) & Modeling
    # Note: run_forecasting handles the preparation, training, and evaluation internally
    run_forecasting(clean_data, OUTPUT_DIR)

    print("\n" + "="*60)
    print("   ALL TASKS COMPLETED SUCCESSFULLY   ")
    print(f"   Results available in: ./{OUTPUT_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()