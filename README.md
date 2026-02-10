# 🚀 Loan Credit Risk – End-to-End MLOps Pipeline

A **production-grade Machine Learning & MLOps project** that predicts **loan approval risk** using a fully containerized, reproducible, and observable ML system.

This project demonstrates **real-world MLOps skills**: data pipelines, validation, feature engineering, model training, MLflow tracking, Docker, Docker Compose, and API deployment.

---

## 🎯 Project Objective

Build a **loan / credit risk prediction system** that:

* Trains ML models on real-world data
* Tracks experiments and models using **MLflow**
* Serves predictions via a **FastAPI REST API**
* Runs reliably using **Docker & Docker Compose**

This mirrors how ML systems are built and deployed in **fintech & enterprise environments**.

---

## 🧠 Architecture Overview

```
Data Ingestion
      ↓
Data Validation
      ↓
Feature Engineering
      ↓
Model Training + Evaluation
      ↓
MLflow (Experiments & Model Registry)
      ↓
FastAPI Inference Service
      ↓
Docker & Docker Compose
```

---

## 🧩 Tech Stack

| Category            | Tools                 |
| ------------------- | --------------------- |
| Language            | Python                |
| ML                  | scikit-learn          |
| API                 | FastAPI               |
| Experiment Tracking | MLflow                |
| Containerization    | Docker                |
| Orchestration       | Docker Compose        |
| Logging             | Custom logging module |
| Serialization       | joblib                |
| Data                | Pandas, NumPy         |

---

## 📁 Project Structure

```
loan-credit-risk-mlops/
│
├── src/
│   ├── api/                 # FastAPI inference service
│   ├── data_ingestion/      # Raw data loading
│   ├── data_validation/     # Schema & quality checks
│   ├── feature_engineering/ # Feature transformations
│   ├── training/            # Model training + MLflow
│   ├── evaluation/          # Metrics calculation
│   └── utils/               # Logging utilities
│
├── models/                  # Saved models & registry
├── data/                    # Raw / processed data
├── logs/                    # Application logs
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🔥 Key Features

### ✅ Production-Grade ML Pipeline

* Modular pipeline (ingestion → validation → training)
* Strict schema & missing-value validation
* Reproducible feature engineering

### ✅ MLflow Integration

* Experiment tracking
* Metric & parameter logging
* Model registry with versioning

### ✅ FastAPI Inference API

* `/health` endpoint
* `/predict` endpoint
* OpenAPI docs at `/docs`

### ✅ Dockerized Deployment

* Slim Python image
* Reproducible runtime
* Environment-safe execution

### ✅ Docker Compose Orchestration

* Multi-service setup
* Persistent volumes for models & logs
* One-command startup

---

## 🚀 How to Run the Project

### 1️⃣ Build Docker Image

```bash
docker build -t loan-risk-api .
```

---

### 2️⃣ Start Services (API + Volumes)

```bash
docker compose up
```

---

### 3️⃣ Access Services

| Service    | URL                                                          |
| ---------- | ------------------------------------------------------------ |
| API Health | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) |
| API Docs   | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)     |
| MLflow UI  | [http://127.0.0.1:5000](http://127.0.0.1:5000)               |

---

### 4️⃣ Train Model (Inside Docker – Recommended)

```bash
docker compose exec loan-risk-api python src/training/train.py
```

This logs:

* Parameters
* Metrics
* Model artifacts
* Model versions (MLflow Registry)

---

## 📊 MLflow Tracking

MLflow automatically tracks:

* Experiment: **Loan-Credit-Risk**
* Accuracy and evaluation metrics
* Model versions under **LoanRiskModel**
* Artifacts & metadata

---

## 🧠 What This Project Demonstrates

* Real-world MLOps system design
* Dependency & environment management
* Experiment reproducibility
* Model lifecycle management
* API-based ML deployment
* Docker & DevOps mindset

---

## 💼 Resume / Interview Highlights

You can confidently say:

* “Built an end-to-end MLOps pipeline with MLflow and Docker”
* “Implemented model versioning and experiment tracking”
* “Deployed a FastAPI ML service using Docker Compose”
* “Handled real production issues like dependency drift”

---

## 🔮 Future Improvements

* Load models directly from MLflow registry in API
* CI/CD with GitHub Actions
* Cloud deployment (AWS / GCP)
* Model drift monitoring
* Authentication & authorization

---

## 👤 Author

**Naveen Banoth**
Backend & MLOps Engineer
Python | FastAPI | Docker | MLflow
