# LendingClub Policy Optimization: DL vs Offline RL

This project demonstrates an end-to-end workflow for building and comparing a **Supervised Deep Learning (DL)** model and an **Offline Reinforcement Learning (RL)** agent for loan approval decisions.

## Project Overview

The goal is to decide whether to approve or deny a loan application.
-   **Deep Learning Approach**: Predicts the *risk* of default. Approves if risk is low.
-   **Reinforcement Learning Approach**: Learns a policy to maximize *profit*. Approves if the expected financial return is positive.

## Directory Structure

```text
lending_club_project/
├── data/                   # Dataset storage (train.csv, test.csv)
├── models/                 # Saved PyTorch models (dl_model.pth, rl_model.pth)
├── notebooks/              # Python scripts for each stage
│   ├── 1_eda_preprocessing.py   # Data cleaning & Feature Engineering
│   ├── 2_dl_model.py            # DL Model Training
│   ├── 3_offline_rl.py          # RL Agent Training
│   └── 4_analysis_comparison.py # Evaluation & Comparison
├── report.md               # Final Analysis Report
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Environment Setup

1.  **Prerequisites**: 
    - Python 3.8 or higher
    - pip (Python package installer)

2.  **Create a Virtual Environment** (Optional but recommended):
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**:
    Install all required libraries using the provided `requirements.txt` file:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Data Setup**:
    - Download the LendingClub dataset (`accepted_2007_to_2018Q4.csv`) from Kaggle.
    - Place the file in a known location.
    - **Important**: Open `notebooks/1_eda_preprocessing.py` and update the `DATA_PATH` variable to point to your downloaded CSV file.
    - *Current Configured Path*: `c:\Users\Uday\OneDrive\Documents\shodh\accepted_2007_to_2018Q4.csv`

## Reproduction Steps

To reproduce the findings and generate the final report, run the following scripts in order:

### Step 1: Data Preprocessing
Loads raw data, cleans it, scales features, and splits into train/test sets.
```bash
python notebooks/1_eda_preprocessing.py
```
*Output*: Creates `data/train.csv` and `data/test.csv`.

### Step 2: Train Deep Learning Model
Trains a Multi-Layer Perceptron (MLP) to predict default probability.
```bash
python notebooks/2_dl_model.py
```
*Output*: Saves model to `models/dl_model.pth` and prints AUC/F1 metrics.

### Step 3: Train Offline RL Agent
Trains a Q-Learning agent to estimate the value of approving/denying loans.
```bash
python notebooks/3_offline_rl.py
```
*Output*: Saves agent to `models/rl_model.pth` and prints estimated policy value.

### Step 4: Analysis & Comparison
Evaluates both models on the test set, compares their decisions, and calculates financial impact.
```bash
python notebooks/4_analysis_comparison.py
```
*Output*: Generates `results.txt` and prints a summary of the comparison (DL Policy Value vs RL Policy Value).

## Final Report
After running the pipeline, refer to `report.md` for a detailed analysis of the results, methodology, and conclusions.
