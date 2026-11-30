# End-to-End Customer Churn MLOps Pipeline

An automated, containerized Machine Learning pipeline for predicting customer churn, featuring experiment tracking, CI/CD automation, and live cloud deployment.

## Live API Demo
- **Interactive Swagger UI:** [https://onrender.com](https://onrender.com)
- **Health Check Endpoint:** [https://onrender.com](https://onrender.com)

## Tech Stack
- **Machine Learning & Tracking:** Scikit-Learn (Random Forest), MLflow, Joblib
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **Containerization & CI/CD:** Docker, GitHub Actions
- **Cloud Hosting:** Render

## Architecture & Workflow
1. **Model Training & Tracking (`train.py`):** Trains a Random Forest classifier and logs parameters, accuracy metrics, and model artifacts (`model.pkl`) using MLflow.
2. **CI/CD Automation (`.github/workflows/ci-cd.yml`):** Automatically installs dependencies, runs model training, validates artifacts, and builds the Docker image on every push to `main`.
3. **API Serving (`main.py`):** Exposes `/predict` and `/` endpoints via FastAPI to serve real-time churn predictions.
4. **Deployment (`Dockerfile`):** Containerizes the application and deploys it automatically to Render.
5.
