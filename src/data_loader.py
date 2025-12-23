# src/data_loader.py
import pandas as pd

def load_data(file_path):
    """데이터 로드 함수"""
    try:
        print(f"[Step] Loading data from {file_path}...")
        df = pd.read_excel(file_path) # xlsx 파일인 경우
        print(f"[Info] Data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"[Error] Failed to load data: {e}")
        raise e