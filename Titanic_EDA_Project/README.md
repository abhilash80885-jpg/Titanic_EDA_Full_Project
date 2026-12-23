# Titanic Exploratory Data Analysis (EDA) — Task 5

## Project objective
Explore the Titanic passenger dataset using statistical summaries and visualizations to identify patterns, trends, relationships, and data-quality issues.

## Tools
Python 3.10+, Pandas, Matplotlib, Seaborn, Jupyter Notebook.

## Project structure
- `data/titanic.csv` — downloaded dataset (created by the download script)
- `notebooks/Titanic_EDA.ipynb` — complete step-by-step notebook
- `src/download_data.py` — downloads the public CSV
- `src/eda_analysis.py` — reusable analysis and chart-generation script
- `outputs/figures/` — generated PNG charts
- `outputs/tables/` — generated CSV summary tables
- `Titanic_EDA_Report.pdf` — project report

## Setup (Windows PowerShell)
```powershell
cd path\to\Titanic_EDA_Project
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/download_data.py
python src/eda_analysis.py
jupyter notebook
```
Open `notebooks/Titanic_EDA.ipynb` and run cells from top to bottom.

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Dataset
The project uses the Seaborn example Titanic dataset (891 passenger records, 15 columns in the commonly distributed version). Source repository:
https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv
Raw CSV:
https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv

The Seaborn example dataset is a teaching dataset and may differ from other Titanic versions (for example, Kaggle's train/test files). Do not mix versions during analysis.

## Main analysis performed
1. Load data and inspect `head()`, `shape`, `columns`, `dtypes`, `info()`.
2. Calculate `describe()`, categorical `value_counts()`, and missing-value counts.
3. Visualize missingness, survival distribution, age and fare histograms, class/sex survival, age/fare boxplots, scatterplots, correlation heatmap, and pairplot.
4. Export charts and summary tables.
5. Interpret findings and document limitations.

## Important interpretation note
This is exploratory analysis, not a causal study or a machine-learning prediction project. Associations in the data do not prove causation. Missing cabin/deck and age information should be reported rather than silently treated as known values.
