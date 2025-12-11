# LendingClub Policy Optimization Report

## 1. Executive Summary
This project explores the use of Deep Learning (DL) and Offline Reinforcement Learning (RL) to optimize loan approval decisions. While the DL model focuses on minimizing default risk, the RL agent aims to maximize total financial return (profit). Our analysis compares these two approaches to understand their trade-offs and business impact.

## 2. Methodology

### Data Preprocessing
- **Dataset**: LendingClub Loan Data (2007-2018).
- **Features**: Loan amount, interest rate, grade, employment length, home ownership, income, DTI, etc.
- **Preprocessing**:
    - Missing values imputed with median.
    - Categorical variables one-hot encoded.
    - Numeric features scaled using `StandardScaler`.
    - **Crucial Step**: Original `loan_amnt` and `int_rate` were preserved to calculate accurate financial rewards for the RL agent.

### Model 1: Deep Learning (Risk Prediction)
- **Goal**: Predict the probability of loan default (`loan_status` = Charged Off/Default).
- **Architecture**: Multi-Layer Perceptron (MLP) with 2 hidden layers (128, 64 units) and Dropout.
- **Loss Function**: Binary Cross Entropy (BCE).
- **Policy**: Deny if Predicted Probability of Default > 0.5.

### Model 2: Offline RL (Profit Maximization)
- **Goal**: Learn a policy $\pi(s)$ to approve/deny loans to maximize expected return.
- **Environment**:
    - **State**: Applicant features.
    - **Action**: 0 (Deny), 1 (Approve).
    - **Reward**:
        - Deny: $0$
        - Approve & Paid: $+ \text{Loan Amount} \times \text{Interest Rate}$
        - Approve & Default: $- \text{Loan Amount}$
- **Algorithm**: Q-Learning (DQN-style) trained on the static dataset (Offline RL).

## 3. Results

### Deep Learning Performance
- **AUC-ROC**: 0.71
- **F1-Score**: ~0.80 (Driven by high recall/approval rate)
- **Accuracy**: ~80%

### RL Agent Performance
- **Average Estimated Policy Value**: $16.33 per loan
- **Total Estimated Portfolio Value (Test Set)**: $4,395,307.61

### Comparison & Financial Impact
- **Policy Agreement**: 18.73%
- **DL Policy Value**: $-213,397,911.23
- **RL Policy Value**: $4,395,307.61
- **Max Possible Value (Oracle)**: $218,529,015.34

## 4. Analysis & Discussion

### Metrics Selection
- **DL (AUC/F1)**: The DL model achieved a decent AUC (0.71), indicating it can rank risk reasonably well. However, the standard classification threshold of 0.5 led to a **catastrophic financial result**.
- **RL (Policy Value)**: The RL agent, by optimizing for profit directly, achieved a positive return. It learned that avoiding a default (loss of principal) is far more important than gaining interest, leading to a much stricter policy.

### Policy Divergence
We observed a significant divergence:
1.  **DL Approved / RL Denied (121,852 cases)**: The DL model approved a vast number of loans that the RL agent rejected. This suggests the DL model's probability estimates, while ranking correctly, were often below 0.5, triggering an approval. However, even a 10-20% risk of default is financially toxic given the asymmetry between principal loss and interest gain. The RL agent correctly identified these as negative expected value.
2.  **DL Denied / RL Approved (0 cases)**: The RL agent was strictly more conservative than the DL model in this experiment. It did not find "high risk but high reward" opportunities that the DL model missed; rather, it acted as a safety filter.

### Conclusion
The Deep Learning model, while technically "accurate" in terms of classification metrics, failed the business objective because it treated false positives and false negatives equally (or implicitly so via the 0.5 threshold). The Offline RL agent, incorporating the reward structure, learned a **conservative but profitable** policy, turning a potential $213M loss into a $4.4M profit. This demonstrates the critical importance of aligning the loss function (or reward) with the actual business KPI.

## 5. Future Steps
1.  **Advanced RL Algorithms**: Implement CQL (Conservative Q-Learning) to better handle the distribution shift in offline RL (avoiding OOD actions).
2.  **Better Reward Modeling**: Incorporate operational costs, cost of capital, and time value of money into the reward function.
3.  **Online A/B Testing**: Deploy the RL policy on a small fraction of traffic to validate offline estimates.
