# Practical 8: Model Evaluation & Selection - Complete Guide

## Learning Objectives
1.  **Master Cross-Validation**: Understand and implement K-Fold Cross-Validation to assess model performance robustly.
2.  **Hyperparameter Tuning**: Apply Grid Search and Randomized Search to optimize model parameters.
3.  **Evaluation Metrics**: Compare models using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.
4.  **Bias-Variance Tradeoff**: Diagnose underfitting and overfitting using Learning Curves.
5.  **Model Selection**: Systematically compare different algorithms (SVM, Logistic Regression, Random Forest, etc.) to select the best one.
6.  **Pipeline Integration**: Learn how to incorporate scaling and tuning into a seamless workflow.

---

## Phase 0: Environment Setup
Essential libraries for model evaluation and selection.

```python
from sklearn.model_selection import (
    cross_val_score, GridSearchCV, RandomizedSearchCV, 
    learning_curve, KFold, StratifiedKFold, train_test_split
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
```

---

## Phase 1: Cross-Validation (The "Gold Standard")

### Concept
Instead of a single Train/Test split (which can be biased), **Cross-Validation** splits the data into $K$ folds. The model is trained and tested $K$ times, using a different fold as the test set each time.

### Implementation
```python
model = LogisticRegression(max_iter=1000)
# cv=5 means 5-Fold Cross Validation
scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')

print(f"Mean Accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")
```
**Why?** It ensures that every data point is used for testing exactly once. It provides a more reliable estimate of model performance on unseen data.

---

## Phase 2: Hyperparameter Tuning

### Grid Search
Exhaustively searches through a manually specified subset of the hyperparameter space.
*   **Pros**: Guaranteed to find the best combination in the grid.
*   **Cons**: Computationally expensive.

```python
param_grid = {
    'C': [0.1, 1, 10], 
    'kernel': ['linear', 'rbf']
}
grid = GridSearchCV(SVC(), param_grid, cv=5)
grid.fit(X_train, y_train)
print(grid.best_params_)
```

### Randomized Search
Samples a fixed number of parameter settings from specified distributions.
*   **Pros**: Faster, often finds a near-optimal solution.
*   **Cons**: No guarantee of finding the absolute best combination.

```python
from scipy.stats import randint
param_dist = {'n_estimators': randint(50, 200), 'max_depth': randint(3, 10)}
rand_search = RandomizedSearchCV(RandomForestClassifier(), param_dist, n_iter=20)
```

---

## Phase 3: Learning Curves (Diagnostics)

### Diagnosing Bias vs. Variance
A **Learning Curve** plots the training and validation scores against the number of training samples.

1.  **High Bias (Underfitting)**:
    *   Both Training and Validation scores are low.
    *   They converge quickly.
    *   *Solution*: Increase model complexity (add features, remove regularization).

2.  **High Variance (Overfitting)**:
    *   Training score is very high (near 1.0).
    *   Validation score is significantly lower.
    *   There is a large "gap" between the lines.
    *   *Solution*: Get more data, increase regularization, simplify model.

```python
train_sizes, train_scores, test_scores = learning_curve(model, X, y, cv=5)
```

---

## Phase 4: Model Comparison Strategy

To select the best model, follow this workflow:
1.  **Define Candidates**: List algorithms (e.g., Logistic Regression, SVM, RF, KNN).
2.  **Baseline**: Run 5-Fold CV on default parameters to get a baseline.
3.  **Tune**: Run Grid/Random Search on the top 2-3 performing candidates.
4.  **Validate**: Compare the tuned models on a held-out test set or via nested CV.
5.  **Visualize**: Use boxplots to see the spread of CV scores.

### Visualizing Comparison
```python
plt.boxplot(results, labels=names)
plt.title('Algorithm Comparison')
plt.show()
```

---

## Summary of Techniques

| Technique | Goal | When to use |
| :--- | :--- | :--- |
| **Train/Test Split** | Quick evaluation | Large datasets, rapid prototyping |
| **K-Fold CV** | Robust evaluation | Small-to-medium datasets, final validation |
| **Stratified K-Fold** | Handle imbalance | Classification with imbalance classes |
| **Grid Search** | Fine-tuning | Refining a promising model |
| **Learning Curve** | Debugging | Diagnosing under/overfitting |

---

**Practical Status**: Completed
**Next Steps**: Apply these evaluation techniques to the 'Titanice' or 'Housing' datasets.
