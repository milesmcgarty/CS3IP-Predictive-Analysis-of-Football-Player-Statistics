# Predictive Analysis of Football Player Statistics

This project applies machine learning techniques to predict **next-season expected goals (xG)** for professional football players using historical performance data.

The work focuses on modelling short-term performance persistence and longer-term player development trends through both statistical and temporal models.

---

## Aims and Objectives

* Predict next-season xG using historical player data
* Compare multiple modelling approaches (Baseline, Linear Regression, XGBoost, LSTM)
* Analyse player performance trends over time
* Evaluate model performance using MAE, RMSE, and R²

---

## Dataset

* **Source:** FBref (via worldfootballR)
* **Seasons:** 2018–2023
* **Format:** Player–Season level data

### Features used:

* Age
* Minutes played
* xG (expected goals)
* xA (expected assists)
* Shots
* Touches in penalty area

### Target variable:

* **xG_Next** — next-season expected goals (engineered via temporal shift)

---

## Project Structure

```
├── data/                 # Raw and processed datasets
├── preprocessingscripts/ # Data pipeline scripts
├── models/               # Machine learning models
├── gui/                  # Streamlit application
├── graphs/               # Generated EDA figures
├── .streamlit/           # Streamlit configuration
├── requirements.txt
├── readme
```

---

## Data Pipeline

The dataset is constructed through a multi-stage pipeline:

1. Merge FBref datasets (standard, shooting, passing, possession, playing time)
2. Rename and select modelling features
3. Engineer target variables (xG_Next, Goals_Next)
4. Apply final cleaning:

   * Remove 2017 season (incomplete data)
   * Convert age format
   * Filter low-minute players

> Note: The final dataset (`fbref_FinalModel_no2017.csv`) is already included and can be used directly without rebuilding the pipeline.

---

## Models

* **Naive Baseline**
  Predicts next-season xG = current-season xG

* **Linear Regression**
  Captures linear relationships between features and xG_Next

* **XGBoost**
  Gradient-boosted decision trees modelling non-linear interactions

* **LSTM (Long Short-Term Memory)**
  Temporal model using sequences of player seasons to capture development trends

---

## Evaluation Metrics

* **MAE (Mean Absolute Error)** — primary metric
* **RMSE (Root Mean Squared Error)**
* **R² Score** — variance explained

---

## Installation

### 1. Create virtual environment (recommended)

```
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

---

## How to Run

### Run baseline / model scripts

```
python models/01_baseline.py
```

### Run full model comparison

```
python models/04_model_comparison.py
```

### Launch Streamlit application

```
streamlit run gui/streamlit_gui.py
```

---

## Notes on Reproducibility

* The final cleaned dataset is provided in `data/`
* Rebuilding the dataset from raw FBref files requires `.rds` files and the `pyreadr` package
* All models are trained using a **time-based split** (train ≤ 2020, test = 2021) to avoid data leakage

---

## Author

**Miles McGarty (31006237)**
BSc Computer Science
University of Reading

---
