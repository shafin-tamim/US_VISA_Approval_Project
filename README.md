# US Visa Approval Prediction
## Overview

This project provides an end-to-end machine learning application to predict whether a US visa application will be approved or denied. It includes data ingestion, validation, transformation, model training, and a FastAPI-based web interface for inference.

## Features

- Data pipeline for ingestion, validation, transformation, and model training
- Predictive model using scikit-learn / XGBoost / CatBoost compatible components
- FastAPI web app for user input and visa decision prediction
- Configurable YAML-based model and schema settings
- Artifact storage for trained models and transformed datasets

## Repository Structure

- `app.py` - FastAPI application entrypoint
- `template.py` - Input data wrapper and inference pipeline loader
- `us_visa/` - core project package
  - `components/` - pipeline components for ingestion, validation, transformation, training, and evaluation
  - `pipline/` - training and prediction pipeline classes
  - `configuration/` - database / config connectors
  - `constants/` - constant definitions
  - `entity/` - data classes for artifacts and config
  - `exception/` - custom exception classes
  - `logger/` - logging utilities
  - `utils/` - helper utilities
- `config/` - YAML configuration files for model selection and data schema
- `artifact/` - generated artifacts, including trained model and transformed datasets
- `requirements.txt` - Python dependencies
- `Dockerfile` - containerization instructions

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-org/Visa_Aproval.git
   cd Visa_Aproval
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. Ensure a trained model exists at `artifact/<timestamp>/model_trainer/trained_model/model.pkl`.
2. Start the FastAPI app:
   ```bash
   python app.py
   ```
3. Open the browser at:
   ```
   http://127.0.0.1:8080
   ```

## Usage

The web interface accepts the following visa application inputs:

- `continent`
- `education_of_employee`
- `has_job_experience`
- `requires_job_training`
- `no_of_employees`
- `region_of_employment`
- `prevailing_wage`
- `unit_of_wage`
- `full_time_position`
- `company_age`

Submit the form to receive a prediction: **Visa Approved ✅** or **Visa Denied ❌**.

## Model Configuration

- `config/model.yaml` defines the model search and hyperparameter grid, including `KNeighborsClassifier` and `RandomForestClassifier`.
- `config/schema.yaml` defines the dataset schema, column types, and transformation columns.

## Docker

Build the Docker image:
```bash
docker build -t visa-approval-app .
```

Run the container:
```bash
docker run -p 8080:8080 visa-approval-app
```

## Notes

- The prediction pipeline loads the latest model file from the `artifact/` directory.
- If no trained model is available, the app raises a `FileNotFoundError` during startup.
- Adjust input preprocessing and schema definitions in `config/schema.yaml` as needed.

## Project SS

![US Visa Approval Screenshot](ss/Screenshot%202026-08-02%20234330.png)

## License

This project is provided under the license included in `LICENSE`.
