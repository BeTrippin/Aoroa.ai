# src/utils.py
import random
import os
import numpy as np
# torch나 tensorflow 사용 시 해당 라이브러리 시드 고정 코드 추가 필요

def set_seed(seed=42):
    """실험 재현성을 위한 시드 고정"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    print(f"[Info] Random seed set to {seed}")