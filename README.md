# Insurance Claim Prediction - Binary Classification

Predicting whether an insurance policyholder will file a claim, using gradient boosting models with consensus-based feature selection and hyperparameter optimization.

## Problem Statement

Given 50 anonymized features about insurance policyholders, predict the probability of a claim being filed. The dataset is highly imbalanced with only 3.6% positive class (claim filed).

## Dataset

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `train.csv` | 476,169 | 52 | Training data (50 features + id + target) |
| `test.csv` | 119,043 | 51 | Test data (50 features + id, no target) |

- **Target**: Binary (0 = no claim, 1 = claim filed)
- **Class distribution**: 96.4% negative, 3.6% positive
- **Features**: 50 anonymized features (mix of categorical and numerical)
- **Evaluation metric**: Normalized Gini Coefficient

## Approach

### 1. Feature Importance Analysis

Used 5 different methods to rank feature importance:

- Mutual Information (handles both categorical and numerical)
- Random Forest (with balanced class weights)
- XGBoost (with scale_pos_weight for imbalance)
- LightGBM (with native categorical support)
- CatBoost (with native categorical handling)

Combined all methods into a **consensus ranking** by normalizing scores to 0-1 and averaging across methods.

### 2. Feature Selection

Tested feature subsets systematically (10, 15, 20, 25, 30, 35, 40, 45, 51 features) and found **25 features** to be optimal:
- 7 categorical features
- 18 numerical features

### 3. Hyperparameter Tuning

Tuned each model with 30 random search iterations using 5-fold stratified cross-validation:

| Model | CV AUC | Test AUC | Tuning Time |
|-------|--------|----------|-------------|
| **CatBoost** | **0.6383** | **0.6366** | 7913s |
| XGBoost | 0.6294 | 0.6329 | 363s |
| LightGBM | 0.6286 | 0.6310 | 265s |

### 4. Best Model Configuration

**CatBoost** with native categorical feature handling:

```
iterations: 300
depth: 5
learning_rate: 0.05
l2_leaf_reg: 1
subsample: 0.9
min_data_in_leaf: 1
border_count: 128
auto_class_weights: Balanced
```

### 5. Ensemble

Final predictions use an average of CatBoost and LightGBM outputs.

## Results

| Metric | Value |
|--------|-------|
| Best CV AUC | 0.6383 |
| Best Test AUC | 0.6366 |
| Normalized Gini | 0.273 |

## Key Findings

- CatBoost with native categorical handling outperforms XGBoost and LightGBM on this dataset
- 25 features is the sweet spot; using all 50 adds noise without improving performance
- Consensus feature ranking across 5 methods provides robust feature selection
- Proper class imbalance handling (balanced weights, scale_pos_weight) is critical
- Stratified cross-validation preserves the 3.6% positive class ratio in each fold

## Tech Stack

- Python 3.12
- pandas, numpy, scipy
- scikit-learn
- XGBoost (with enable_categorical)
- LightGBM (with categorical_feature)
- CatBoost (with cat_features)
- matplotlib (for visualizations)

## How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn xgboost lightgbm catboost matplotlib

# Open the notebook
jupyter notebook notebook.ipynb
```

## Project Structure

```
.
|-- notebook.ipynb      # Main analysis notebook
|-- train.csv           # Training data
|-- test.csv            # Test data
|-- README.md           # This file
```

## Author

Krish
