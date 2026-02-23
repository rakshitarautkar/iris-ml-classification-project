# Practical 8: Model Evaluation & Selection
## Comprehensive Explanation & Guide

**Course:** 316316 | **Practical:** 8 of 15 | **Duration:** 2 Hours | **CO:** CO5

---

## Learning Outcomes

1. Understand cross-validation techniques
2. Perform k-fold cross-validation
3. Implement grid search for hyperparameter tuning
4. Compare evaluation metrics for classification and regression
5. Create and analyze learning curves
6. Detect overfitting and underfitting
7. Select optimal models using scoring methods
8. Apply stratified cross-validation for imbalanced data
9. Implement randomized search for efficiency
10. Best practices in model evaluation

---

## Key Concepts

### 1. Cross-Validation Overview

**What is Cross-Validation?**
- A technique to assess model performance on unseen data
- Divides dataset into k folds (typically 5 or 10)
- Trains on k-1 folds, tests on 1 fold
- Repeats k times, each fold becomes test set once
- Final score is the average of all fold scores

**Why Use Cross-Validation?**
- Prevents overfitting to test set
- Makes use of entire dataset for both training and testing
- Provides more robust performance estimates
- Reduces variance in performance estimates

### 2. K-Fold Cross-Validation

**Process:**
```
Original Data (100 samples)
│
├─ Fold 1: Train on [2,3,4,5] → Test on [1]
├─ Fold 2: Train on [1,3,4,5] → Test on [2]
├─ Fold 3: Train on [1,2,4,5] → Test on [3]
├─ Fold 4: Train on [1,2,3,5] → Test on [4]
└─ Fold 5: Train on [1,2,3,4] → Test on [5]

Final Score = Mean of all fold scores
```

**Types:**
- **k-Fold CV**: Standard cross-validation
- **Stratified k-Fold CV**: For classification, maintains class distribution
- **Time Series Split**: For sequential data
- **LeaveOneOut CV**: k = number of samples (expensive)

### 3. Hyperparameter Tuning

**What are Hyperparameters?**
- Parameters set before training (not learned from data)
- Examples: learning rate, max_depth, regularization strength
- Different values → Different model performance

**Grid Search:**
- Tests ALL combinations of hyperparameter values
- Exhaustive but comprehensive
- Best for small parameter spaces
- Returns best parameter combination

**Randomized Search:**
- Tests RANDOM combinations
- Faster than grid search
- Works well for large parameter spaces
- Often finds near-optimal parameters

### 4. Evaluation Metrics

**Classification Metrics:**

| Metric | Formula | Use Case |
|--------|---------|----------|
| Accuracy | (TP+TN)/(Total) | Overall correctness |
| Precision | TP/(TP+FP) | False positives critical |
| Recall | TP/(TP+FN) | False negatives critical |
| F1-Score | 2×(P×R)/(P+R) | Balanced metric |
| AUC-ROC | Area under ROC curve | Ranking & probability |

**Regression Metrics:**

| Metric | Formula | Interpretation |
|--------|---------|-----------------|
| MAE | Mean absolute error | Average error magnitude |
| MSE | Mean squared error | Penalizes large errors |
| RMSE | √MSE | Same units as target |
| R² | 1 - SS_res/SS_tot | % variance explained |
| MAPE | Mean % absolute error | Relative error |

### 5. Learning Curves

**What are Learning Curves?**
- Plot training vs validation score vs training set size
- Diagnose bias-variance tradeoff
- Identify need for more data vs more features

**Interpretations:**

```
High Bias (Underfitting):        High Variance (Overfitting):
Both curves low                   Train high, val low
→ Need more features/complexity   → Need more data/regularization

Good Fit:
Both curves high and close together
```

### 6. Model Selection Strategy

**Step-by-step approach:**
1. **Split data**: 70% train, 30% test (after preprocessing)
2. **Cross-validate**: Use k-fold CV on training data
3. **Tune hyperparameters**: Grid/random search
4. **Select model**: Choose based on CV scores
5. **Evaluate**: Test on held-out test set
6. **Finalize**: Retrain on entire dataset

---

## Implementation Guide

### Phase 1: Data Preparation

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold, StratifiedKFold, cross_val_score, 
    GridSearchCV, RandomizedSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
from sklearn.datasets import load_breast_cancer
X, y = load_breast_cancer(return_X_y=True)

# Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train_scaled.shape}")
print(f"Test set: {X_test_scaled.shape}")
```

### Phase 2: K-Fold Cross-Validation

```python
# Simple k-fold CV
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
model = LogisticRegression(max_iter=1000)

# Cross-validate
scores = cross_val_score(
    model, X_train_scaled, y_train, 
    cv=kfold, scoring='accuracy'
)

print(f"CV Scores: {scores}")
print(f"Mean CV Score: {scores.mean():.4f}")
print(f"Std Dev: {scores.std():.4f}")

# Stratified k-fold for imbalanced data
stratified_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores_stratified = cross_val_score(
    model, X_train_scaled, y_train, 
    cv=stratified_kfold, scoring='accuracy'
)

print(f"\nStratified CV Scores: {scores_stratified}")
```

### Phase 3: Grid Search for Hyperparameter Tuning

```python
# Define hyperparameter grid
param_grid = {
    'C': [0.001, 0.01, 0.1, 1, 10],
    'penalty': ['l2'],
    'solver': ['lbfgs'],
}

# Grid search
grid_search = GridSearchCV(
    LogisticRegression(max_iter=1000),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,  # Use all processors
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.4f}")

# Test best model
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {test_accuracy:.4f}")
```

### Phase 4: Randomized Search (for efficiency)

```python
from scipy.stats import uniform, randint

param_dist = {
    'C': uniform(0.001, 10),
    'penalty': ['l2'],
    'solver': ['lbfgs'],
}

random_search = RandomizedSearchCV(
    LogisticRegression(max_iter=1000),
    param_dist,
    n_iter=10,  # Test 10 random combinations
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train_scaled, y_train)

print(f"Best parameters: {random_search.best_params_}")
print(f"Best CV score: {random_search.best_score_:.4f}")
```

### Phase 5: Multiple Scoring Metrics

```python
from sklearn.metrics import make_scorer

scoring = {
    'accuracy': 'accuracy',
    'precision': make_scorer(precision_score),
    'recall': make_scorer(recall_score),
    'f1': make_scorer(f1_score)
}

grid_search = GridSearchCV(
    LogisticRegression(max_iter=1000),
    param_grid,
    cv=5,
    scoring=scoring,
    refit='f1'  # Select best based on F1-score
)

grid_search.fit(X_train_scaled, y_train)
results_df = pd.DataFrame(grid_search.cv_results_)
print(results_df[['param_C', 'mean_test_accuracy', 'mean_test_precision', 
                    'mean_test_recall', 'mean_test_f1']])
```

### Phase 6: Learning Curves

```python
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    LogisticRegression(max_iter=1000),
    X_train_scaled, y_train,
    cv=5,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='accuracy',
    n_jobs=-1
)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

# Plot
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, 'o-', label='Training score', color='blue')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')
plt.plot(train_sizes, val_mean, 'o-', label='Validation score', color='red')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2, color='red')
plt.xlabel('Training Set Size')
plt.ylabel('Score')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
```

### Phase 7: Model Comparison

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42)
}

results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='f1')
    results[name] = {'mean': scores.mean(), 'std': scores.std()}
    print(f"{name}: {scores.mean():.4f} (+/- {scores.std():.4f})")

# Visualize
models_list = list(results.keys())
means = [results[m]['mean'] for m in models_list]
stds = [results[m]['std'] for m in models_list]

plt.figure(figsize=(10, 6))
plt.bar(models_list, means, yerr=stds, capsize=5, alpha=0.7)
plt.ylabel('F1-Score')
plt.title('Model Comparison (5-Fold CV)')
plt.ylim([0, 1])
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

---

## Best Practices

1. **Always use cross-validation** on training data, not just one train-test split
2. **Use stratified k-fold** for classification to maintain class distribution
3. **Scale features** before cross-validation
4. **Use appropriate scoring metrics** for your problem (not just accuracy)
5. **Perform hyperparameter tuning** within cross-validation loop
6. **Check learning curves** to diagnose bias-variance issues
7. **Use multiple metrics** for comprehensive evaluation
8. **Don't tune on test set** - it leads to overfitting
9. **Consider computational cost** - use randomized search for large spaces
10. **Document all results** for reproducibility

---

## Common Pitfalls & Solutions

| Pitfall | Problem | Solution |
|---------|---------|----------|
| Single train-test split | High variance | Use k-fold CV |
| No stratification | Class imbalance issues | Use StratifiedKFold |
| Tuning on test set | Overoptimistic results | Use CV on training set |
| Not scaling features | Algorithm bias | StandardScaler/MinMaxScaler |
| Ignoring computation | Takes too long | RandomizedSearchCV |
| Single metric | Incomplete evaluation | Use multiple metrics |

---

## Exercises

1. **Exercise 1**: Implement 5-fold CV with LogisticRegression on breast cancer dataset
2. **Exercise 2**: Perform grid search to find optimal C and penalty parameters
3. **Exercise 3**: Create learning curves and identify if model is under/overfitting
4. **Exercise 4**: Compare 3 different models using cross-validation
5. **Exercise 5**: Use multiple scoring metrics and select best model based on F1-score

---

## Summary

Model evaluation and selection is crucial for building robust ML systems. Key takeaways:
- **Cross-validation** provides reliable performance estimates
- **Grid/randomized search** finds optimal hyperparameters
- **Learning curves** diagnose bias-variance tradeoff
- **Multiple metrics** give comprehensive view of model performance
- **Proper evaluation prevents overfitting** to test set

---

*Practical 8: Model Evaluation & Selection*  
*Last Updated: January 2026*
