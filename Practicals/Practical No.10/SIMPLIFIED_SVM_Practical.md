# Practical 9: Support Vector Machines (SVM)

**Course Code:** 316316 | **Practical:** 9 | **Duration:** 2 Hours  
**Course Outcome:** CO4 | **Lab Outcome:** Implement SVM model on given dataset

---

## Objective

Implement Support Vector Machines (SVM) to classify data using different kernel types and evaluate performance.

---

## Theory

### What is SVM?

Support Vector Machine (SVM) is a supervised learning algorithm used for classification and regression. It finds the optimal hyperplane that separates different classes with maximum margin.

**Key Concepts:**
- **Hyperplane:** Decision boundary separating classes
- **Support Vectors:** Data points closest to hyperplane
- **Margin:** Distance between hyperplane and nearest points
- **Kernel:** Function to handle non-linear data

### Types of Kernels

| Kernel | Use | Best For |
|--------|-----|----------|
| Linear | Linearly separable data | Simple, fast classification |
| RBF (Radial Basis Function) | Non-linear patterns | Most common, handles curved boundaries |
| Polynomial | Polynomial relationships | Complex patterns |

---

## Materials Required

### Software
- Python 3.7+
- Jupyter Notebook
- Libraries: numpy, pandas, scikit-learn, matplotlib

### Dataset
- Iris dataset (built-in scikit-learn)
- OR any classification dataset with 2+ classes

---

## Procedure

### Step 1: Import Libraries

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries imported successfully!")
```

### Step 2: Load Dataset

```python
# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

print(f"Dataset shape: {X.shape}")
print(f"Number of classes: {len(np.unique(y))}")
print(f"Classes: {target_names}")
```

### Step 3: Data Preprocessing

```python
# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Scale features (IMPORTANT for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data scaled successfully!")
```

### Step 4: Train SVM with Different Kernels

#### A. Linear Kernel

```python
print("\n=== SVM with Linear Kernel ===")

# Create and train SVM
svm_linear = SVC(kernel='linear', C=1.0, random_state=42)
svm_linear.fit(X_train_scaled, y_train)

# Predictions
y_pred_linear = svm_linear.predict(X_test_scaled)

# Evaluation
accuracy_linear = accuracy_score(y_test, y_pred_linear)
print(f"Accuracy: {accuracy_linear:.4f}")
print(f"Number of Support Vectors: {len(svm_linear.support_vectors_)}")
```

#### B. RBF Kernel

```python
print("\n=== SVM with RBF Kernel ===")

# Create and train SVM
svm_rbf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_rbf.fit(X_train_scaled, y_train)

# Predictions
y_pred_rbf = svm_rbf.predict(X_test_scaled)

# Evaluation
accuracy_rbf = accuracy_score(y_test, y_pred_rbf)
print(f"Accuracy: {accuracy_rbf:.4f}")
print(f"Number of Support Vectors: {len(svm_rbf.support_vectors_)}")
```

#### C. Polynomial Kernel

```python
print("\n=== SVM with Polynomial Kernel ===")

# Create and train SVM
svm_poly = SVC(kernel='poly', C=1.0, degree=2, random_state=42)
svm_poly.fit(X_train_scaled, y_train)

# Predictions
y_pred_poly = svm_poly.predict(X_test_scaled)

# Evaluation
accuracy_poly = accuracy_score(y_test, y_pred_poly)
print(f"Accuracy: {accuracy_poly:.4f}")
print(f"Number of Support Vectors: {len(svm_poly.support_vectors_)}")
```

### Step 5: Compare Results

```python
# Create comparison table
results = {
    'Kernel': ['Linear', 'RBF', 'Polynomial'],
    'Accuracy': [accuracy_linear, accuracy_rbf, accuracy_poly],
    'Support Vectors': [
        len(svm_linear.support_vectors_),
        len(svm_rbf.support_vectors_),
        len(svm_poly.support_vectors_)
    ]
}

results_df = pd.DataFrame(results)
print("\n=== Kernel Comparison ===")
print(results_df)
```

### Step 6: Detailed Evaluation (Using Best Model)

```python
# Use RBF (usually best performer)
best_model = svm_rbf
y_pred = y_pred_rbf

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n=== Confusion Matrix ===")
print(cm)

# Detailed Report
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=target_names))
```

### Step 7: Visualization

```python
# Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=target_names, yticklabels=target_names)
plt.title('SVM - RBF Kernel\nConfusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('svm_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualization saved!")
```

---

## Observations & Analysis

### Questions to Answer

1. **Kernel Comparison:**
   - Which kernel gave the best accuracy?
   - Why might RBF perform better than Linear?

2. **Support Vectors:**
   - How many support vectors did each kernel identify?
   - What do support vectors represent?

3. **Performance:**
   - How well does the model classify each iris species?
   - Are there any classes that are misclassified?

### Typical Results

```
Linear Kernel:
- Accuracy: 95-97%
- Support Vectors: 30-40

RBF Kernel:
- Accuracy: 97-99%
- Support Vectors: 20-30

Polynomial Kernel:
- Accuracy: 95-98%
- Support Vectors: 25-35
```

---

## Important Notes

### Feature Scaling (CRITICAL!)

SVM is distance-based and highly sensitive to feature scaling. Always normalize features:

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Use training scaler!
```

### When to Use Each Kernel

- **Linear:** Data is linearly separable
- **RBF:** Default choice, works for most cases
- **Polynomial:** Suspect polynomial relationships

### Hyperparameters

- **C:** Regularization (larger = stricter)
- **gamma:** Kernel coefficient for RBF (larger = more complex)

---

## Precautions

⚠️ **Do NOT** forget to scale features before training  
⚠️ **Do NOT** fit scaler on test data separately  
⚠️ **Do NOT** skip train-test split  
⚠️ **Do NOT** use different random_state values for reproducibility  

---

## Practice Exercise

Try these variations:

1. **Different Dataset:** Use the Breast Cancer dataset instead
   ```python
   from sklearn.datasets import load_breast_cancer
   data = load_breast_cancer()
   ```

2. **Test Hyperparameters:** Try C values [0.1, 1, 10, 100]
   ```python
   for C in [0.1, 1, 10, 100]:
       svm = SVC(kernel='rbf', C=C)
       svm.fit(X_train_scaled, y_train)
       print(f"C={C}: Accuracy={svm.score(X_test_scaled, y_test):.4f}")
   ```

3. **Custom Data:** Create synthetic non-linear data and compare kernels

---

## Expected Output Example

```
Dataset shape: (150, 4)
Number of classes: 3
Classes: ['setosa' 'versicolor' 'virginica']

Training samples: 120
Testing samples: 30

=== SVM with Linear Kernel ===
Accuracy: 1.0000
Number of Support Vectors: 32

=== SVM with RBF Kernel ===
Accuracy: 1.0000
Number of Support Vectors: 25

=== SVM with Polynomial Kernel ===
Accuracy: 0.9667
Number of Support Vectors: 28

=== Kernel Comparison ===
     Kernel  Accuracy  Support Vectors
0     Linear    1.0000               32
1        RBF    1.0000               25
2 Polynomial    0.9667               28

=== Classification Report ===
              precision    recall  f1-score   support
      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00        10
   virginica       1.00      1.00      1.00        10
```

---

## Conclusion

### What You Learned

✅ How SVM works for classification  
✅ Different kernel types and their applications  
✅ Importance of feature scaling  
✅ How to evaluate SVM models  
✅ How kernels affect performance  

### Key Takeaways

1. **SVM is powerful** for both linear and non-linear classification
2. **Feature scaling is mandatory** for SVM
3. **RBF kernel is versatile** - good default choice
4. **Fewer support vectors** indicate simpler decision boundary
5. **Always compare kernels** to find best for your data

---

## References

- Scikit-learn SVM: https://scikit-learn.org/stable/modules/svm.html
- MSBTE Manual 316316
- Iris Dataset: https://en.wikipedia.org/wiki/Iris_flower_data_set

---

## Evaluation Checklist

- [ ] Libraries imported without errors
- [ ] Dataset loaded successfully
- [ ] Data preprocessed and scaled
- [ ] SVM trained with Linear kernel
- [ ] SVM trained with RBF kernel
- [ ] SVM trained with Polynomial kernel
- [ ] Models compared and results tabulated
- [ ] Confusion matrix created
- [ ] Classification report generated
- [ ] Visualization produced and saved
- [ ] Analysis questions answered
- [ ] Exercise attempted

---

**Practical Completed:** ☐  
**Date:** _______________  
**Signature:** _______________

