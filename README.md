# Aoroa Labs AI/ML Assignment: Task 2
**Data Analysis & Modeling / 데이터 분석 및 모델링**

- **Applicant (지원자):** [Kim Kyeong Tae]
- **Date (제출일):23 December 2025

---

## 📌 Project Overview (프로젝트 개요)

This repository contains the solution for **Task 2** of the Aoroa Labs AI/ML Researcher assignment. The project implements a reproducible analysis pipeline for e-commerce transaction data, focusing on customer segmentation and sales forecasting.

본 저장소는 아로아랩스 AI/ML 연구원 채용 과제 **Task 2**의 수행 결과를 담고 있습니다. 이커머스 거래 데이터를 기반으로 재현 가능한(Reproducible) 분석 파이프라인을 구축하였으며, 고객 세분화 및 매출 예측을 수행합니다.

### Key Tasks (주요 과제)
1.  **Task 2-1: Customer Segmentation (고객 세분화)**
    - Analyzed behavioral patterns based on 'Shopping Modes' (Time/Discount).
    - Identified 8 customer segments using K-Means clustering.
    - 쇼핑 모드(이용 시간/할인율)에 따른 행동 패턴 분석.
    - 비지도 학습(K-Means)을 활용하여 8개 고객 세그먼트 도출.

2.  **Task 2-2: Sales Forecasting (매출 예측)**
    - Engineered 70+ time-series features (Cyclic encoding, Lags, EMA).
    - Compared LightGBM, XGBoost, and Prophet models (Winner: LightGBM, MAPE 3.80%).
    - 시계열 데이터 특성 엔지니어링 (70개 이상의 파생 변수).
    - LightGBM, XGBoost, Prophet 모델 비교 및 최적 모델 선정 (LightGBM 최종 채택).

---
## 📊 Outputs (결과물 설명)


## 📂 Project Structure (폴더 구조)

The project is organized into a modular `src` package for maintainability.
유지보수와 확장성을 위해 기능별로 모듈화된 `src` 패키지 구조를 따릅니다.

```text
├── main.py                 # Entry Point (Main execution script / 메인 실행 파일)
├── requirements.txt        # Dependencies (의존성 패키지 목록)
├── aiml_test_data.xlsx     # Input Data (Must be in root / 원본 데이터 파일)
├── README.md               # Project Documentation (설명 문서)
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Data Loading & Integrity Check (데이터 로드)
│   ├── preprocessor.py     # Preprocessing & Missing Value Handling (전처리)
│   ├── eda.py              # Exploratory Data Analysis & Viz (EDA 및 시각화)
│   ├── clustering.py       # Task 2-1: Feature Engineering & Clustering (군집화)
│   ├── forecasting.py      # Task 2-2: Time-series Engineering & Modeling (예측)
│   └── utils.py            # Utilities (Seed fixing / 유틸리티)
└── output/                 # Output Artifacts (결과물 저장소)```
```
## 🚀 Installation & Usage (설치 및 실행)

### 1. Prerequisites (사전 요구사항)
- **Python 3.8+** is required.
- The dataset file **`aiml_test_data.xlsx`** must be placed in the **root directory** of the project.
- Python 3.8 이상 버전을 권장합니다.
- 분석할 데이터 파일 **`aiml_test_data.xlsx`** 이 프로젝트 최상위(Root) 경로에 위치해야 합니다.

### 2. Installation (설치)
Install the required Python dependencies using `pip`.
아래 명령어를 통해 분석에 필요한 라이브러리를 설치합니다.

```bash
pip install -r requirements.txt
```
### 3. Execution (실행)
Run the `main.py` script to execute the full analysis pipeline (**Preprocessing → EDA → Clustering → Forecasting**).
`main.py`를 실행하면 전처리부터 예측까지 모든 과정이 순차적으로 수행되며, 결과는 `output/` 폴더에 저장됩니다.

```bash
python main.py
```

## 📊 Outputs (결과물 설명)

Upon successful execution, the `output/` directory will contain the following artifacts:
스크립트 실행이 완료되면 `output/` 디렉토리에 다음 파일들이 생성됩니다.

### 1. Data & Models (데이터 및 모델)
* **`user_segmentation_results.csv`**:
    User data tagged with 8 distinct customer segments (e.g., Standard VIP, Discount Champions).
    (8개 세그먼트가 태깅된 유저별 데이터)
* **`best_model_importance.csv`**:
    Top 15 feature drivers for the winning forecast model.
    (최종 예측 모델의 주요 변수 중요도 Top 15)
* **`models/`**:
    Directory containing the serialized model files (JSON/TXT) and metadata.
    (학습된 모델 파일 및 메타데이터 저장 폴더)

### 2. Visualizations (시각화 리포트)
* **`shopping_mode_analysis.png`**:
    6-panel analysis showing user distribution, revenue contribution, and behavioral metrics by Shopping Mode.
    (쇼핑 모드별 유저 행동 패턴 및 매출 기여도 분석)
* **`segmentation_tsne.png`**:
    2D t-SNE projection visualizing the separation of the 8 customer segments.
    (고객 세그먼트 분포 시각화)
* **`timeseries_eda.png`**:
    Daily sales timeline, weekly seasonality, and monthly trends.
    (일별 매출 추세 및 요일/월별 계절성 분석)
* **`forecast_comparison.png`**:
    Performance comparison plot of Actual Sales vs. Baseline, Prophet, XGBoost, and LightGBM predictions.
    (실제 매출 vs 모델별 예측 비교 그래프)

---

## 🧠 Methodology (주요 적용 방법론)

### 1. Customer Segmentation: "Approach 2" (고객 세분화)
* **Per-Mode Clustering:** Instead of clustering the entire user base at once, users were first split by **'Shopping Mode'** (Standard 10m/0%, Discount 15m/Sale, Premium 30m/0%) to respect distinct behavioral patterns.
* **K-Means:** Applied K-Means clustering within each mode to identify actionable sub-groups (e.g., "Discount VIPs" vs "Discount Casuals").
* **모드별 군집화:** 전체 고객을 한 번에 군집화하는 대신, '쇼핑 모드'별로 나누어 군집화하여 비즈니스 액션의 구체성을 확보했습니다.

### 2. Sales Forecasting: Advanced Feature Engineering (매출 예측)
* **70+ Features:** Generated comprehensive features including **Cyclic Encoding** (Day/Month sin-cos), **EMA** (Exponential Moving Average), and **Behavioral Lags** (Yesterday's mode counts) to capture trends without data leakage.
* **Model Selection:** Validated Baseline, Prophet, XGBoost, and LightGBM using **TimeSeriesSplit**. LightGBM was selected as the winner (MAPE 3.80%).
* **고도화된 특성 공학:** 단순 시계열뿐만 아니라 Cyclic Encoding, 지수이동평균(EMA), 쇼핑 모드 선행 지표 등 70개 이상의 파생 변수를 생성하여 모델 성능을 극대화했습니다.
