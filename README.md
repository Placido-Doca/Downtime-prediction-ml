# Downtime Prediction – Machine Learning

Predictive Maintenance project using machine learning to forecast machine downtime in a manufacturing environment.

## Project Overview

This project was developed as part of a university course. Two classification models were trained and evaluated to predict whether a machine will experience downtime within the next 30 minutes.

## Models Used

- **Logistic Regression** – baseline classification model with class weighting and custom decision threshold (0.41)
- **Random Forest** – ensemble model with feature engineering, cyclic time encoding, and Gini-based feature importance

## Features

- Shift, weekday, season
- Time since last failure
- Downtime flags (last 15 min / 1h / 8h)
- Cyclic hour encoding (sin/cos)
- Shift × Article interaction term

## Results

Both models were evaluated using ROC-AUC, Confusion Matrix, Precision, Recall and F1-Score.

## Data

Original data is not included for privacy reasons. An anonymized sample dataset (`MH25_anonym.csv`) with replaced article IDs is provided for reproducibility.

## Tech Stack

![R](https://img.shields.io/badge/R-276DC3?style=flat&logo=r&logoColor=white)

**Packages:** `caret`, `ranger`, `pROC`, `ggplot2`, `dplyr`, `lubridate`
