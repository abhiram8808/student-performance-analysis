# Student Performance Analysis and Grade Prediction

## Project Overview

This project analyzes student academic performance and uses Machine Learning to predict final examination grades based on academic, personal, family, and lifestyle-related information.

An interactive web application built using Streamlit allows users to enter student information and receive a predicted final grade.

## Objectives

- Analyze student academic performance.
- Explore relationships between study time, absences, and grades.
- Visualize important patterns in student data.
- Train and evaluate Machine Learning regression models.
- Predict final grades using student information.
- Build an interactive prediction application.

## Dataset

**Source:** UCI Machine Learning Repository – Student Performance Dataset.

- Dataset file: `student-mat.csv`
- Records: 395 students
- Features: 33 columns
- Target variable: `G3` (final examination grade)

The dataset represents students from Portuguese schools. Its findings may not generalize to all schools or student populations.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Joblib

## Machine Learning Models

1. Linear Regression
2. Random Forest Regressor

Models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Structure

```text
student-performance-analysis/
├── data/
│   └── student-mat.csv
├── models/
│   ├── student_grade_model.pkl
│   ├── feature_columns.pkl
│   └── model_metrics.pkl
├── notebooks/
│   └── 01_data_analysis.ipynb
├── src/
│   └── app.py
├── visualizations/
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/abhiram8808/student-performance-analysis.git
cd student-performance-analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
python -m streamlit run src/app.py
```

## Features

- Exploratory Data Analysis
- Data visualization
- Machine Learning grade prediction
- Model performance dashboard
- Interactive student information form
- Prediction history

## Important Note

The model uses G1 and G2 (previous examination grades) to predict G3. Therefore, predictions assume that the first and second examination grades are already available.

Predictions are estimates, not guaranteed academic outcomes.

## Author

AI & Data Science Undergraduate

