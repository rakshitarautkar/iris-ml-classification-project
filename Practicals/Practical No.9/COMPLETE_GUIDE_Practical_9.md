# Practical 9: Feature Engineering - Complete Guide

## Learning Objectives
1.  **Analyze Distributions**: Use Histograms and Boxplots to detect skewness and outliers.
2.  **Transform Features**: Apply Log, Power, and Box-Cox transformations to normalize data.
3.  **Create Interactions**: Generate Polynomial features to capture non-linear relationships.
4.  **Derive Features**: Use domain knowledge to create Ratios (e.g., Bedroom Density).
5.  **Select Best Features**: Use `SelectKBest` and Statistical tests to remove noise.

---

## Phase 0: Environment Setup
We rely on `pandas` for manipulation and `sklearn.preprocessing` for the math.

```python
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.preprocessing import StandardScaler, PowerTransformer, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression
```

---

## Phase 1: The Philosophy of Engineering
"Data is the fuel, Models are the engine."
If you put low-quality fuel into a Ferrari, it won't run fast. Feature Engineering is refining the fuel.

### 1.1 Skewness
Most ML algorithms (Linear Regression, SVM, KNN) prefer "Bell Curves" (Normal Distribution).
*   **Problem**: Real data (Price, Income) often has a "Long Tail" (Skewed).
*   **Solution**: Compress the tail using `np.log1p()` or `np.sqrt()`.

### 1.2 Interactions
Linear models assume independence ($y = aX_1 + bX_2$).
But often, $X_1$ depends on $X_2$.
*   **Example**: The value of a "Pool" depends on the "Size of the House".
*   **Solution**: Create $X_3 = X_1 \times X_2$.

---

## Phase 2: Implementation Workflow

### Step 1: Transformation
```python
# Handle Skewness
df['Log_Income'] = np.log1p(df['MedianIncome'])
```

### Step 2: Ratios (Domain Knowledge)
```python
# Create Density Metric
df['PeoplePerRoom'] = df['Population'] / df['TotalRooms']
```

### Step 3: Polynomials (Automated Interactions)
```python
poly = PolynomialFeatures(degree=2)
interaction_data = poly.fit_transform(df[['Age', 'Income']])
```

### Step 4: Selection (Cleaning)
```python
# Keep top 10 features
selector = SelectKBest(f_regression, k=10)
X_new = selector.fit_transform(X, y)
```

---

## Summary of Dataset (California Housing)
We use the **California Housing** dataset.
*   **Target**: Median House Value.
*   **Key Features**: Median Income, House Age, Average Rooms, Latitude/Longitude.
*   **Challenge**: Raw features are somewhat correlated and skewed. Feature engineering significantly boosts the $R^2$ score.

---

**Next Steps**:
Proceed to Practical 10 (Ensemble Methods) to see how combining models can further improve results.
