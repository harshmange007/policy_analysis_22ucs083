# Policy Optimization for Financial Decision-Making

## Overview

This project explores the application of **Supervised Deep Learning** and **Offline Reinforcement Learning (RL)** to optimize the loan approval process for a fintech organization. Using the **LendingClub Loan Data**, we aim to build predictive models that balance profitability and risk in financial decision-making.

## Objectives

1. Understand and preprocess the LendingClub dataset.
2. Build a deep learning classifier to predict loan defaults.
3. Frame the problem as an offline RL task for loan approval optimization.
4. Train and evaluate an RL policy that maximizes expected financial return.
5. Compare and analyze supervised vs. reinforcement learning approaches.

## Project Directory

```
loan_policy_project/
├── data/
│   ├── raw/                # Original LendingClub dataset
│   ├── processed/          # Cleaned & transformed data (train/val/test)
│   └── samples/            # Subsets for quick experimentation
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb      # Data exploration & preprocessing
│   ├── 02_Supervised_DL_Model.ipynb    # Deep Learning model (MLP)
│   ├── 03_Offline_RL_FittedQ.ipynb     # RL framing and Q-learning agent
│   └── 04_DL_model.ipynb               # Standalone DL model training notebook
├── results/
│   └── figures/            # Plots and visualizations
├── requirements.txt        # Dependencies
└── README.md               # Project documentation
```
## create environment
python3 -m venv venv
source venv/bin/activate      # on Windows: venv\\Scripts\\activate
pip install -r requirements.txt

## Run Notebooks
01_EDA_Preprocessing.ipynb → cleans, encodes, and splits the dataset
02_Supervised_DL_Model.ipynb → trains MLP to predict default probability
03_Offline_RL_FittedQ.ipynb → builds RL environment, trains fitted-Q agent
04_DL_model.ipynb → reusable DL training notebook (PyTorch standalone)

## Results

Outputs (AUC/F1 for DL, mean reward for RL) are saved automatically in /results

## Dataset

**Source:** [LendingClub Loan Data (2007–2018)](https://www.kaggle.com/datasets/wordsforthewise/lending-club).

Each record includes borrower details, loan amount, interest rate, and repayment status. The dataset enables prediction of whether a loan will be fully paid or defaulted.

### Target Variable

* **loan_status_binary**: 0 = Fully Paid, 1 = Defaulted

### Key Features Used

* `loan_amnt`, `int_rate`, `annual_inc`, `dti`, `revol_util`, `emp_length_num`, `term`, `grade`, `home_ownership`, `purpose`, `addr_state`

## Methodology

### 1️⃣ Data Preprocessing

* Cleaned missing values and standardized numeric features.
* Encoded categorical variables using one-hot encoding.
* Created derived features like `emp_length_num`.
* Split data into train, validation, and test sets.

### 2️⃣ Supervised Learning (Deep Learning Model)

* Implemented a **Multi-Layer Perceptron (MLP)** using PyTorch.
* Objective: predict probability of loan default.
* **Metrics:** AUC, F1-score.
* Saved the best model (`dl_model_best.joblib`) based on validation AUC.

### 3️⃣ Offline Reinforcement Learning

* Defined state, action, and reward:

  * **State (s):** Applicant feature vector.
  * **Action (a):** {0: Deny, 1: Approve}.
  * **Reward (r):** +interest gain if paid, −principal loss if default.
* Trained a **Fitted-Q Learning** model using RandomForestRegressor.
* Evaluated with estimated mean reward and policy comparisons.

### 4️⃣ Evaluation & Comparison

| Metric         | Behavioural Cloning (BC) | Q-policy (RL)              |
| -------------- | ------------------------ | -------------------------- |
| Mean Reward    | -0.0021                  | +0.0551                    |
| Approval Rate  | ~70%                     | 61.9%                      |
| Interpretation | Safe imitation           | Reward-optimized decisions |

**Key Insight:** RL policy improves expected profit while maintaining controlled approval rates.

### 5️⃣ Visualization Highlights

* **ROC Curve (BC):** Demonstrates baseline discrimination ability.
* **Reward Distributions:** RL policy shows broader positive tail.
* **Q(s,1)−Q(s,0) Histogram:** Measures confidence margin in policy decisions.
* **Mean Reward Bar Chart:** Clear improvement of RL over BC.

## Results Summary

* **Deep Learning Model:** Achieved solid classification performance; AUC and F1 confirm reliable risk prediction.
* **Offline RL Agent:** Outperformed the supervised model in expected reward by focusing on high-return applicants.
* **Comparison:** RL policy yielded a +27× improvement in average expected reward per loan compared to BC.

## Conclusion

Both models contribute to intelligent financial decision-making. The Deep Learning model serves as a strong baseline for default prediction, while the RL policy optimizes profitability. Together, they demonstrate how machine learning can enhance data-driven lending strategies.

## Future Work

* Implement full **CQL (Conservative Q-Learning)** using `d3rlpy`.
* Incorporate **Fitted Q Evaluation (FQE)** for better policy value estimation.
* Explore **causal modeling** to handle the synthetic deny bias.
* Add fairness and risk-sensitive regularization for real-world deployment.

## Author

**Harsh Mange**
*Data Science & Machine Learning Researcher*

---

**Submitted for:** Policy Optimization for Financial Decision-Making — Internship/Assessment Project.

