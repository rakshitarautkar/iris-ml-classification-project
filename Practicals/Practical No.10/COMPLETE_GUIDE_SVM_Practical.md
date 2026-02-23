# Practical 4.5: Support Vector Machines (SVM)
## Complete Implementation Guide

**Course Code:** 316316 | **Practical:** SVM Deep Dive | **Duration:** 3 Hours | **Mapped CO:** CO4  
**MSBTE Manual Reference:** Practical #9 - "Implement program to train an SVM model on given dataset"

---

## Learning Outcomes

By completing this practical, students will be able to:

1. Understand Support Vector Machine theory and concepts
2. Implement SVM for binary classification
3. Implement SVM for multi-class classification
4. Apply different SVM kernels (Linear, RBF, Polynomial, Sigmoid)
5. Train Support Vector Regression (SVR) models
6. Perform hyperparameter tuning (C, gamma, kernel selection)
7. Compare SVM performance with other classifiers
8. Handle imbalanced datasets with SVM
9. Visualize decision boundaries and support vectors
10. Apply SVM to real-world datasets

---

## Practical Significance

Support Vector Machines are powerful supervised learning algorithms that work well for both classification and regression tasks. SVMs are particularly effective in high-dimensional spaces and with non-linear decision boundaries when using appropriate kernels. Understanding SVM implementation is crucial for machine learning engineers as SVMs are widely used in industry for:
- Text classification (spam detection)
- Image recognition and face detection
- Medical diagnosis (disease prediction)
- Stock market prediction
- Sentiment analysis

---

## Industry/Employer Expected Outcomes

- Ability to implement SVM for real-world classification problems
- Knowledge of kernel selection and hyperparameter tuning
- Understanding of SVM advantages over other algorithms
- Capability to evaluate and compare SVM models
- Practical experience with scikit-learn SVM implementations

---

## Prerequisites

- Python 3.7+
- NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn
- Understanding of supervised learning and ML workflow
- Completion of Practical 1-3 (Installation, Preprocessing, Data Reading)

---

## Datasets for This Practical

1. **Iris Dataset** - Built-in, 150 samples, 4 features, 3 classes
2. **Breast Cancer Dataset** - Built-in, 569 samples, 30 features, 2 classes
3. **Custom Binary Dataset** - Simple 2D dataset for visualization
4. **Wine Classification** - 178 samples, 13 features, 3 classes

---

## PART 1: SVM Theory & Fundamentals

### What is SVM?

Support Vector Machines find the optimal hyperplane that maximizes the margin between different classes. The key concepts are:

- **Hyperplane:** Decision boundary that separates classes
- **Support Vectors:** Data points closest to the decision boundary
- **Margin:** Distance between hyperplane and support vectors
- **Kernel:** Function that maps data to higher dimensions for non-linear separation

### SVM Kernels

| Kernel | Formula | Best For | Use Case |
|--------|---------|----------|----------|
| **Linear** | `w · x + b` | Linearly separable data | Text classification, high-dimensional |
| **RBF (Radial Basis Function)** | `exp(-γ\|\|x-x'\|\|²)` | Non-linear patterns | Most general purpose |
| **Polynomial** | `(w · x + b)^d` | Polynomial relationships | Image classification |
| **Sigmoid** | `tanh(γ(w · x) + b)` | Neural network-like | Similar to neural networks |

### Key Hyperparameters

- **C (Regularization):** Controls misclassification penalty (larger = stricter)
- **gamma (γ):** Kernel coefficient (larger = closer influence)
- **kernel:** Type of kernel function to use

---

## PART 2: Step-by-Step Implementation

### Phase 0: Environment Setup

```bash
# Activate virtual environment
source ml_env/bin/activate

# Or using conda
conda activate ml_env

# Navigate to practical directory
cd ML_Course/practicals/

# Create directory for this practical
mkdir -p practical_svm
cd practical_svm

# Start Jupyter
jupyter notebook
```

### Phase 1: Import Libraries & Load Data

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_breast_cancer, make_moons, make_circles
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.metrics import (confusion_matrix, classification_report, accuracy_score,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             mean_squared_error, r2_score)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("Libraries imported successfully!")
```

### Phase 2: Load and Explore Data

```python
# Load Iris dataset (for simplicity and visualization)
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

print(f"Dataset shape: {X.shape}")
print(f"Number of classes: {len(np.unique(y))}")
print(f"Classes: {target_names}")
print(f"Features: {feature_names}")

# Convert to DataFrame for easier exploration
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y
print("\nDataset preview:")
print(df.head())
print("\nDataset statistics:")
print(df.describe())
```

### Phase 3: Data Preprocessing

```python
# Split data into train and test sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")

# Standardize features (IMPORTANT for SVM!)
# SVM is sensitive to feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nScaled training data:")
print(f"Mean: {X_train_scaled.mean(axis=0)}")
print(f"Std: {X_train_scaled.std(axis=0)}")
```

---

## PART 3: SVM Classification - Binary Classification

### 3.1 Binary Classification on Iris Dataset (2 classes)

```python
# Filter to binary classification (class 0 vs class 1)
binary_mask = y != 2
X_binary = X_train_scaled[y_train[y_train != 2].index] if hasattr(y_train, 'index') else X_train_scaled[y_train != 2]
y_binary = y_train[y_train != 2]

X_binary_test = X_test_scaled[y_test != 2]
y_binary_test = y_test[y_test != 2]

# Train SVM with Linear kernel
svm_linear = SVC(kernel='linear', C=1.0, random_state=42)
svm_linear.fit(X_binary, y_binary)

# Predictions
y_pred = svm_linear.predict(X_binary_test)

# Evaluation
print("=== SVM Linear Kernel - Binary Classification ===")
print(f"Accuracy: {accuracy_score(y_binary_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_binary_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_binary_test, y_pred):.4f}")
print(f"F1-Score: {f1_score(y_binary_test, y_pred):.4f}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_binary_test, y_pred)}")
print(f"\nClassification Report:\n{classification_report(y_binary_test, y_pred)}")
```

---

## PART 4: SVM Multi-class Classification

### 4.1 Train SVM with Different Kernels

```python
# Dictionary to store models and results
svm_models = {}
results = []

# Different kernels to test
kernels = ['linear', 'rbf', 'poly']

for kernel in kernels:
    # Create and train SVM
    svm = SVC(kernel=kernel, C=1.0, random_state=42, probability=True)
    svm.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = svm.predict(X_test_scaled)
    
    # Store model
    svm_models[kernel] = svm
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    results.append({
        'Kernel': kernel,
        'Accuracy': accuracy,
        'Precision': precision_score(y_test, y_pred, average='weighted'),
        'Recall': recall_score(y_test, y_pred, average='weighted'),
        'F1-Score': f1_score(y_test, y_pred, average='weighted')
    })
    
    print(f"\n=== SVM with {kernel.upper()} Kernel ===")
    print(f"Number of Support Vectors: {len(svm.support_vectors_)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Classification Report:\n{classification_report(y_test, y_pred, target_names=target_names)}")

# Compare results
results_df = pd.DataFrame(results)
print("\n=== Kernel Comparison ===")
print(results_df)
```

### 4.2 Visualize Results

```python
# Create comparison plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, kernel in enumerate(kernels):
    svm = svm_models[kernel]
    y_pred = svm.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
    axes[idx].set_title(f'SVM - {kernel.upper()} Kernel\nAccuracy: {accuracy_score(y_test, y_pred):.3f}')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('svm_kernel_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("Comparison plot saved!")
```

---

## PART 5: Hyperparameter Tuning

### 5.1 Grid Search for Optimal Parameters

```python
# Define parameter grid
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
    'kernel': ['linear', 'rbf', 'poly']
}

# Grid Search with Cross-Validation
svm_grid = SVC(probability=True)
grid_search = GridSearchCV(svm_grid, param_grid, cv=5, n_jobs=-1, verbose=1)

print("Starting Grid Search... This may take a few minutes.")
grid_search.fit(X_train_scaled, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation Score: {grid_search.best_score_:.4f}")

# Evaluate best model on test set
best_svm = grid_search.best_estimator_
y_pred_best = best_svm.predict(X_test_scaled)

print(f"\n=== Best SVM Model Performance ===")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Classification Report:\n{classification_report(y_test, y_pred_best, target_names=target_names)}")
```

### 5.2 Visualization of Hyperparameter Effects

```python
# Test C parameter
C_values = [0.01, 0.1, 1, 10, 100]
accuracies = []

for C in C_values:
    svm_c = SVC(kernel='rbf', C=C, random_state=42)
    svm_c.fit(X_train_scaled, y_train)
    y_pred_c = svm_c.predict(X_test_scaled)
    accuracies.append(accuracy_score(y_test, y_pred_c))

plt.figure(figsize=(10, 5))
plt.plot(C_values, accuracies, marker='o', linewidth=2, markersize=8)
plt.xlabel('C (Regularization Parameter)', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Effect of C Parameter on SVM Performance', fontsize=14)
plt.xscale('log')
plt.grid(True, alpha=0.3)
plt.savefig('svm_c_parameter_effect.png', dpi=300, bbox_inches='tight')
plt.show()

print("Hyperparameter effect plot saved!")
```

---

## PART 6: Support Vector Regression (SVR)

### 6.1 Regression Problem

```python
# Create synthetic regression dataset
from sklearn.datasets import make_regression

X_reg, y_reg = make_regression(n_samples=100, n_features=4, noise=20, random_state=42)

# Split data
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# Scale features
scaler_reg = StandardScaler()
X_train_reg_scaled = scaler_reg.fit_transform(X_train_reg)
X_test_reg_scaled = scaler_reg.transform(X_test_reg)

# Train SVR with different kernels
print("=== Support Vector Regression ===\n")

svr_results = []

for kernel in ['linear', 'rbf', 'poly']:
    # Train SVR
    svr = SVR(kernel=kernel, C=100, gamma='scale')
    svr.fit(X_train_reg_scaled, y_train_reg)
    
    # Predictions
    y_pred_reg = svr.predict(X_test_reg_scaled)
    
    # Metrics
    mse = mean_squared_error(y_test_reg, y_pred_reg)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_reg, y_pred_reg)
    
    svr_results.append({
        'Kernel': kernel,
        'MSE': mse,
        'RMSE': rmse,
        'R² Score': r2
    })
    
    print(f"SVR - {kernel.upper()} Kernel:")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R² Score: {r2:.4f}\n")

# Display results
svr_df = pd.DataFrame(svr_results)
print(svr_df)
```

---

## PART 7: Visualization of Decision Boundaries

### 7.1 2D Visualization (for first 2 features)

```python
# Use first 2 features for visualization
X_train_2d = X_train_scaled[:, :2]
X_test_2d = X_test_scaled[:, :2]

# Create a mesh for decision boundary
h = 0.02  # step size in the mesh
x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

# Train SVM on 2D data
svm_2d = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_2d.fit(X_train_2d, y_train)

# Get decision boundary
Z = svm_2d.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.figure(figsize=(12, 5))

# Plot 1: Decision Boundary
plt.subplot(1, 2, 1)
plt.contourf(xx, yy, Z, levels=np.linspace(Z.min(), Z.max(), 20), cmap='RdBu')
plt.contour(xx, yy, Z, levels=[0], linewidths=2, colors='black')

# Plot training points
scatter = plt.scatter(X_train_2d[:, 0], X_train_2d[:, 1], c=y_train, 
                      cmap='RdBu', edgecolors='black', s=50, alpha=0.7)

# Highlight support vectors
plt.scatter(svm_2d.support_vectors_[:, 0], svm_2d.support_vectors_[:, 1],
            s=200, linewidth=1.5, facecolors='none', edgecolors='green', label='Support Vectors')

plt.xlabel(feature_names[0])
plt.ylabel(feature_names[1])
plt.title('SVM Decision Boundary (RBF Kernel)')
plt.legend()
plt.colorbar(scatter)

# Plot 2: Non-linear data
plt.subplot(1, 2, 2)
# Create non-linear data
X_nl, y_nl = make_moons(n_samples=300, noise=0.15, random_state=42)
X_nl_train, X_nl_test, y_nl_train, y_nl_test = train_test_split(X_nl, y_nl, test_size=0.2, random_state=42)

scaler_nl = StandardScaler()
X_nl_train_scaled = scaler_nl.fit_transform(X_nl_train)

svm_nl = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_nl.fit(X_nl_train_scaled, y_nl_train)

# Decision boundary for non-linear data
x_min_nl = X_nl_train_scaled[:, 0].min() - 1
x_max_nl = X_nl_train_scaled[:, 0].max() + 1
y_min_nl = X_nl_train_scaled[:, 1].min() - 1
y_max_nl = X_nl_train_scaled[:, 1].max() + 1

xx_nl, yy_nl = np.meshgrid(np.arange(x_min_nl, x_max_nl, h),
                            np.arange(y_min_nl, y_max_nl, h))

Z_nl = svm_nl.decision_function(np.c_[xx_nl.ravel(), yy_nl.ravel()])
Z_nl = Z_nl.reshape(xx_nl.shape)

plt.contourf(xx_nl, yy_nl, Z_nl, levels=20, cmap='RdBu')
plt.contour(xx_nl, yy_nl, Z_nl, levels=[0], linewidths=2, colors='black')
plt.scatter(X_nl_train_scaled[:, 0], X_nl_train_scaled[:, 1], c=y_nl_train,
            cmap='RdBu', edgecolors='black', s=50, alpha=0.7)
plt.scatter(svm_nl.support_vectors_[:, 0], svm_nl.support_vectors_[:, 1],
            s=200, linewidth=1.5, facecolors='none', edgecolors='green')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('SVM on Non-linear Data (Moon Dataset)')

plt.tight_layout()
plt.savefig('svm_decision_boundaries.png', dpi=300, bbox_inches='tight')
plt.show()

print("Decision boundary visualization saved!")
```

---

## PART 8: Class Imbalance Handling

### 8.1 Using Class Weights

```python
# Create imbalanced dataset
from sklearn.datasets import load_breast_cancer

bc_data = load_breast_cancer()
X_bc = bc_data.data
y_bc = bc_data.target

# Make it more imbalanced
imbalance_idx = np.random.choice(np.where(y_bc == 1)[0], size=len(np.where(y_bc == 1)[0]) - 30, replace=False)
keep_idx = np.concatenate([np.where(y_bc == 0)[0], imbalance_idx])
X_bc_imb = X_bc[keep_idx]
y_bc_imb = y_bc[keep_idx]

print(f"Class distribution: {np.bincount(y_bc_imb)}")
print(f"Class ratio: {np.bincount(y_bc_imb)[0]/np.bincount(y_bc_imb)[1]:.2f}:1")

# Split data
X_train_bc, X_test_bc, y_train_bc, y_test_bc = train_test_split(
    X_bc_imb, y_bc_imb, test_size=0.2, random_state=42
)

# Scale
scaler_bc = StandardScaler()
X_train_bc_scaled = scaler_bc.fit_transform(X_train_bc)
X_test_bc_scaled = scaler_bc.transform(X_test_bc)

# SVM without class weights
svm_imb = SVC(kernel='rbf', C=1.0, random_state=42)
svm_imb.fit(X_train_bc_scaled, y_train_bc)
y_pred_imb = svm_imb.predict(X_test_bc_scaled)

# SVM with class weights
svm_balanced = SVC(kernel='rbf', C=1.0, class_weight='balanced', random_state=42)
svm_balanced.fit(X_train_bc_scaled, y_train_bc)
y_pred_balanced = svm_balanced.predict(X_test_bc_scaled)

print("\n=== Without Class Weights ===")
print(f"Accuracy: {accuracy_score(y_test_bc, y_pred_imb):.4f}")
print(f"Recall (Minority): {recall_score(y_test_bc, y_pred_imb, pos_label=1):.4f}")
print(f"F1-Score: {f1_score(y_test_bc, y_pred_imb):.4f}")

print("\n=== With Balanced Class Weights ===")
print(f"Accuracy: {accuracy_score(y_test_bc, y_pred_balanced):.4f}")
print(f"Recall (Minority): {recall_score(y_test_bc, y_pred_balanced, pos_label=1):.4f}")
print(f"F1-Score: {f1_score(y_test_bc, y_pred_balanced):.4f}")
```

---

## PART 9: Complete Pipeline with Cross-Validation

### 9.1 Pipeline Creation

```python
# Create a complete pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1.0, random_state=42))
])

# Cross-validation scores
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='accuracy')

print("=== 5-Fold Cross-Validation Results ===")
print(f"Scores: {cv_scores}")
print(f"Mean: {cv_scores.mean():.4f}")
print(f"Std Dev: {cv_scores.std():.4f}")

# Train final model
pipeline.fit(X_train_scaled, y_train)
y_pred_pipeline = pipeline.predict(X_test_scaled)

print(f"\nFinal Test Accuracy: {accuracy_score(y_test, y_pred_pipeline):.4f}")
```

---

## PART 10: Practical Exercises

### Exercise 1: Wine Classification with SVM
```python
# Load wine dataset
from sklearn.datasets import load_wine

wine = load_wine()
X_wine = wine.data
y_wine = wine.target

# TODO: Implement complete SVM pipeline
# 1. Split data (80-20)
# 2. Preprocess features
# 3. Train SVM with different kernels
# 4. Find best parameters using GridSearchCV
# 5. Evaluate on test set
# 6. Create confusion matrix and classification report
```

### Exercise 2: Breast Cancer Prediction
```python
# TODO: Use breast cancer dataset
# Focus on: balanced class weights, hyperparameter tuning, feature importance
```

### Exercise 3: Non-linear Data Classification
```python
# TODO: Generate synthetic non-linear separable data
# Compare Linear vs RBF vs Polynomial kernels
# Visualize decision boundaries
```

---

## Assessment Checklist

- [ ] Successfully installed required libraries
- [ ] Loaded and explored datasets
- [ ] Implemented SVM classification with Linear kernel
- [ ] Implemented SVM classification with RBF kernel
- [ ] Implemented SVM classification with Polynomial kernel
- [ ] Performed hyperparameter tuning with GridSearchCV
- [ ] Implemented Support Vector Regression
- [ ] Compared multiple kernels and displayed confusion matrices
- [ ] Handled class imbalance with class weights
- [ ] Visualized decision boundaries
- [ ] Created evaluation metrics report
- [ ] Completed all practical exercises
- [ ] Generated and saved all plots

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| SVM taking too long | Use `GridSearchCV(..., n_jobs=-1)` or reduce dataset size |
| Poor performance | Ensure features are scaled, try different kernels, tune C and gamma |
| Memory error | Reduce dataset size, use `GridSearchCV(n_jobs=1)` |
| Overfitting | Reduce C value, increase gamma for RBF, use cross-validation |
| Underfitting | Increase C value, decrease gamma, try polynomial kernel |

---

## Key Takeaways

1. **SVM is powerful** for both linear and non-linear classification problems
2. **Feature scaling is CRITICAL** for SVM performance
3. **Kernel selection matters** - different kernels suit different data distributions
4. **Hyperparameter tuning** is essential for optimal performance
5. **Class imbalance** can be handled using class weights
6. **SVM also works for regression** through Support Vector Regression
7. **Cross-validation** ensures reliable model evaluation

---

## References

- Scikit-learn SVM Documentation: https://scikit-learn.org/stable/modules/svm.html
- MSBTE Course Manual 316316
- Support Vector Machines: https://en.wikipedia.org/wiki/Support-vector_machine

---

## Next Steps

- Practice on different datasets
- Experiment with custom datasets
- Explore kernel approximation for large datasets
- Compare SVM with other algorithms (Random Forest, Neural Networks)
- Apply SVM to real-world business problems
