# Screen Balance - Social Media and Mental Health Prediction

## Live Demo

Streamlit App: https://screen-balance.streamlit.app/

## Overview

Screen Balance is an end-to-end data science and machine learning project focused on understanding how social media behavior relates to mental health outcomes.

The repository includes:

- EDA and analysis notebooks
- assignment documentation and reports
- graph-based insights and visualizations
- a deployable machine learning web application

## Problem Statement

Given survey-based social media usage patterns, predict a depression risk category:

- Low Risk
- Medium Risk
- High Risk

## ML Solution Summary

- Task Type: Multi-class classification
- Algorithm Used: Random Forest Classifier
- Training Script: prediction_app/train_model.py
- Inference App: prediction_app/app.py
- Serialized Model: prediction_app/random_forest_model.pkl

Target construction:

- Depression score 1-2 -> Low Risk
- Depression score 3 -> Medium Risk
- Depression score 4-5 -> High Risk

## Current Model Metrics

From the latest training run on the available dataset split:

- Accuracy: 55.67%
- Weighted F1-score: 0.52

Important note:

This dataset is cross-sectional and survey-based. The model captures predictive patterns and associations, not causation.

## Tech Stack

- Python
- Pandas, NumPy
- scikit-learn
- Streamlit

## Repository Structure

```
AI_SUBMISSION/
|- Assignments_Doc/
|- Assignments_ipynb/
|- Dataset/
|  |- smmh.csv
|  |- dataset_link.txt
|- Graphs/
|- prediction_app/
|  |- app.py
|  |- train_model.py
|  |- requirements.txt
|  |- random_forest_model.pkl
|- README.md
|- chatbot_link.txt
|- Filled_EDA_Workbook_Final.docx
|- IEEE_Research_Paper.docx
|- Literature_Review.docx
```

## How to Run Locally

1. Clone the repository.
2. Go to the app folder:

```bash
cd prediction_app
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Train and save the model:

```bash
python train_model.py
```

5. Launch Streamlit app:

```bash
streamlit run app.py
```

## Deployment

This project is deployed on Streamlit Community Cloud using:

- Repository: Varad-Miwale/screen-balance
- Branch: main
- App entry file: prediction_app/app.py

## Inputs Used by the Web App

The app predicts risk based on these features:

- Age
- Average social media time spent per day
- Purposeless social media usage frequency
- Distraction level due to social media
- Worry or anxiety level
- Social comparison frequency
- Sleep issues frequency

## Project Deliverables

- Assignment notebooks and analysis artifacts
- Documented assignment submissions
- Visual insight graphs
- End-to-end deployed ML prediction app

## Disclaimer

This tool is for educational and research demonstration purposes only. It is not a medical diagnostic system and must not be used as a substitute for professional mental health advice.
