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
└── output/                 # Output Artifacts (결과물 저장소)

