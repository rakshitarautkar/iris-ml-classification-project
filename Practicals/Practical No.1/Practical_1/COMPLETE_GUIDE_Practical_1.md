# PRACTICAL 1: Installation of IDE with Necessary Libraries
## Complete How-To Guide & Procedure

---

## 📋 Table of Contents
1. [Learning Outcomes](#learning-outcomes)
2. [Pre-Practical Requirements](#pre-practical-requirements)
3. [Step-by-Step Procedure](#step-by-step-procedure)
4. [IDE Comparison & Selection](#ide-comparison--selection)
5. [Installation Methods by IDE](#installation-methods-by-ide)
6. [Verification & Testing](#verification--testing)
7. [Expected Results](#expected-results)
8. [Troubleshooting](#troubleshooting)
9. [Code Explanation](#code-explanation)
10. [Submission Requirements](#submission-requirements)

---

## 🎯 Learning Outcomes

After completing this practical, you will be able to:

✅ **Understand system requirements** for ML development  
✅ **Install Python 3.9+** and verify installation  
✅ **Create and manage virtual environments** for project isolation  
✅ **Install essential ML libraries** (NumPy, Pandas, Matplotlib, Scikit-learn)  
✅ **Set up an IDE** (Jupyter, Anaconda Navigator, or VS Code)  
✅ **Run Jupyter Notebook** and execute Python code  
✅ **Create and verify** a complete ML development environment  
✅ **Troubleshoot common issues** during setup  
✅ **Write and execute** basic Python programs  
✅ **Understand dependency management** with pip and requirements.txt  

---

## 📋 Pre-Practical Requirements

Before starting, ensure you have:

1. **Administrator Access** to your computer
2. **Internet Connectivity** (at least 50 MB download)
3. **Disk Space:** Minimum 2-3 GB free
4. **Basic Computer Skills:** File navigation, terminal/command prompt
5. **Operating System:** Windows 10+, macOS 10.12+, or Linux

**Time Estimate:** 30-45 minutes (including downloads)

---

## 🔧 Step-by-Step Procedure

### PHASE 1: Python Installation

#### Step 1.1: Download Python

**For All Operating Systems:**

1. Visit: https://www.python.org/downloads/
2. Download Python 3.11 (or 3.10/3.12 - stable versions)
3. Choose correct version:
   - **Windows:** 64-bit executable installer (.exe)
   - **macOS:** Universal installer (.pkg)
   - **Linux:** Already installed, use package manager

#### Step 1.2: Install Python

**Windows Instructions:**

```
1. Run downloaded .exe file
2. ⚠️  IMPORTANT: Check "Add Python to PATH" at bottom
3. Click "Install Now"
4. Wait 2-5 minutes
5. Click "Disable path length limit" (optional but recommended)
6. Click "Close"
```

**macOS Instructions:**

```
1. Double-click downloaded .pkg file
2. Follow the installation wizard
3. Enter admin password when prompted
4. Wait for completion
5. Close installer
```

**Linux (Ubuntu/Debian):**

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv
```

#### Step 1.3: Verify Python Installation

Open terminal/command prompt and run:

```bash
python --version
```

**Expected Output:**
```
Python 3.11.x (or your version)
```

If not recognized:
- **Windows:** Restart computer and retry
- **macOS:** Use `python3` instead of `python`
- **Linux:** Use `python3` explicitly

#### Step 1.4: Verify pip

```bash
pip --version
```

**Expected Output:**
```
pip 23.x.x from /path/to/python (python 3.11)
```

---

### PHASE 2: Virtual Environment Setup

Virtual environments isolate project dependencies and prevent conflicts.

#### Step 2.1: Create Virtual Environment

Navigate to your project folder and run:

```bash
# Windows
python -m venv ml_env

# macOS/Linux
python3 -m venv ml_env
```

This creates a folder named `ml_env` with Python and tools.

#### Step 2.2: Activate Virtual Environment

**Windows (Command Prompt):**
```batch
ml_env\Scripts\activate
```

**Windows (PowerShell):**
```powershell
ml_env\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
source ml_env/bin/activate
```

**Expected Output:**
You should see `(ml_env)` prefix in your terminal, like:
```
(ml_env) C:\Users\YourName\project>
```

#### Step 2.3: Upgrade pip

```bash
pip install --upgrade pip
```

---

### PHASE 3: Install Required Libraries

With virtual environment activated, install libraries one by one:

#### Step 3.1: NumPy (Numerical Computing)

```bash
pip install numpy==1.24.3
```

**Verification:**
```bash
python -c "import numpy; print(numpy.__version__)"
```

#### Step 3.2: Pandas (Data Manipulation)

```bash
pip install pandas==2.0.2
```

**Verification:**
```bash
python -c "import pandas; print(pandas.__version__)"
```

#### Step 3.3: Matplotlib (Visualization)

```bash
pip install matplotlib==3.7.1
```

**Verification:**
```bash
python -c "import matplotlib; print(matplotlib.__version__)"
```

#### Step 3.4: Scikit-learn (ML Algorithms)

```bash
pip install scikit-learn==1.2.2
```

**Verification:**
```bash
python -c "import sklearn; print(sklearn.__version__)"
```

#### Step 3.5: Jupyter Notebook

```bash
pip install jupyter==1.0.0
```

**Verification:**
```bash
jupyter --version
```

#### Step 3.6: Additional Useful Libraries

```bash
pip install scipy seaborn statsmodels plotly
```

#### Step 3.7: Create Requirements File

Save all dependencies for future use:

```bash
pip freeze > requirements.txt
```

This creates `requirements.txt` with all installed packages.

---

### PHASE 4: IDE Setup

Choose ONE IDE to work with:

#### Option A: Jupyter Notebook (Recommended for Learning)

**Start Jupyter:**
```bash
jupyter notebook
```

**Expected Output:**
- Browser opens automatically
- Shows Jupyter interface with file browser
- You can create new notebooks

**Create New Notebook:**
1. Click "New" → "Python 3"
2. Start writing Python code
3. Run cells with Shift+Enter

---

#### Option B: Anaconda Navigator (All-in-One)

**Installation:**
1. Download from: https://www.anaconda.com/download
2. Run installer and follow prompts
3. Launch Anaconda Navigator from Start Menu

**Using Anaconda Navigator:**
1. Open Anaconda Navigator
2. Click "Launch" under Jupyter Notebook
3. Create and run notebooks

**Advantage:** Everything pre-installed

---

#### Option C: VS Code (Professional)

**Installation:**
1. Download from: https://code.visualstudio.com
2. Install and launch VS Code
3. Install "Python" extension
4. Install "Jupyter" extension

**Creating a Python File:**
1. Create new file: `test.py`
2. Write Python code
3. Run with Run button (►)

**Using Jupyter in VS Code:**
1. Create file: `notebook.ipynb`
2. Add code cells
3. Run individual cells

---

## 🔄 IDE Comparison & Selection

| Feature | Jupyter | Anaconda | VS Code |
|---------|---------|----------|---------|
| Learning Curve | Very Easy | Easy | Medium |
| Best For | Learning | Beginners | Professionals |
| Setup Time | 5 min | 15 min | 10 min |
| Pre-installed | Via pip | Yes | No |
| Collaboration | Hard | Medium | Good |
| Code Editing | Limited | Medium | Excellent |
| Debugging | Basic | Good | Excellent |
| Cost | Free | Free | Free |

**Recommendation for This Course:** Start with **Jupyter Notebook**

---

## ✅ Verification & Testing

### Test 1: Python Basic Operations

Create a new Python file or Jupyter cell:

```python
# Test 1: Basic Math
result = 2 + 2
print(f"2 + 2 = {result}")

# Test 2: String Operations
greeting = "Hello, ML!"
print(greeting)

# Test 3: Lists
numbers = [1, 2, 3, 4, 5]
print(f"Numbers: {numbers}")
print(f"Sum: {sum(numbers)}")
```

**Expected Output:**
```
2 + 2 = 4
Hello, ML!
Numbers: [1, 2, 3, 4, 5]
Sum: 15
```

### Test 2: Library Imports

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets

print("✓ NumPy imported successfully")
print("✓ Pandas imported successfully")
print("✓ Matplotlib imported successfully")
print("✓ Scikit-learn imported successfully")
```

**Expected Output:**
```
✓ NumPy imported successfully
✓ Pandas imported successfully
✓ Matplotlib imported successfully
✓ Scikit-learn imported successfully
```

### Test 3: Create Simple Visualization

```python
import matplotlib.pyplot as plt
import numpy as np

# Create data
x = np.linspace(0, 10, 100)
y = np.sin(x)

# Create plot
plt.figure(figsize=(10, 6))
plt.plot(x, y, label='sin(x)', linewidth=2)
plt.xlabel('X axis')
plt.ylabel('Y axis')
plt.title('Simple ML Visualization Test')
plt.legend()
plt.grid(True)
plt.show()

print("✓ Visualization created successfully!")
```

**Expected Output:**
- A smooth sine wave graph appears
- Graph has title, labels, and legend

### Test 4: ML Library Test

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load sample dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"✓ ML Model trained successfully!")
print(f"✓ Model Accuracy: {accuracy:.2%}")
```

**Expected Output:**
```
✓ ML Model trained successfully!
✓ Model Accuracy: 100.00%
```

---

## 📊 Expected Results

### Folder Structure After Setup

```
ML_Project/
├── ml_env/                    (virtual environment)
│   ├── bin/ (or Scripts/)
│   ├── lib/
│   └── pyvenv.cfg
├── requirements.txt           (list of packages)
├── test_installation.py       (test script)
├── notebooks/
│   ├── test_notebook.ipynb    (Jupyter notebook)
│   └── ...
└── README.md                  (project info)
```

### Environment Verification

When you run `pip list`, you should see:

```
numpy                    1.24.3
pandas                   2.0.2
matplotlib               3.7.1
scikit-learn             1.2.2
scipy                    1.11.0
jupyter                  1.0.0
...
```

### System Information

```
Python: 3.11.x
pip: 23.x.x
Virtual Environment: Active
OS: Windows/macOS/Linux
Total Size: ~2-3 GB
```

---

## 🔧 Troubleshooting

### Issue 1: "Python is not recognized"

**Windows Solutions:**
- Reinstall Python and CHECK "Add to PATH"
- Restart computer after installation
- Use full path: `C:\Python311\python.exe`
- Use `py` instead: `py --version`

**macOS/Linux Solutions:**
- Use `python3` instead of `python`
- Check installation: `which python3`

### Issue 2: "pip: command not found"

**Solution:**
```bash
python -m pip --version
python -m pip install numpy
```

### Issue 3: Virtual Environment Won't Activate

**Windows:**
```batch
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
ml_env\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
source ml_env/bin/activate
```

### Issue 4: Library Import Errors

**Solution 1:** Ensure virtual environment is activated
```bash
# You should see (ml_env) prefix
which python
```

**Solution 2:** Reinstall library
```bash
pip uninstall numpy
pip install numpy
```

**Solution 3:** Check Python version compatibility
```bash
python --version
```

### Issue 5: Jupyter Notebook Won't Start

**Solution 1:**
```bash
jupyter notebook --no-browser
# Copy URL into browser
```

**Solution 2:**
```bash
pip uninstall jupyter
pip install jupyter
```

**Solution 3:** Check port (default 8888):
```bash
jupyter notebook --port 8889
```

### Issue 6: Out of Memory/Disk Space

**Free up space:**
- Delete `ml_env` folder (reinstall later)
- Clear pip cache: `pip cache purge`
- Check disk: `df -h` (macOS/Linux) or `dir` (Windows)

---

## 💻 Code Explanation

### Virtual Environment Concept

**What it does:**
```
Creates isolated Python environment with separate package installations
```

**Why it matters:**
```
Project 1: Uses numpy 1.24.3
Project 2: Uses numpy 1.20.0
Without virtual env → Conflict!
With virtual env → Each has its own copy
```

**Visual Representation:**
```
System Python
├── Global Packages
│
Project 1 (ml_env)
├── numpy 1.24.3
├── pandas 2.0.2
└── ...
│
Project 2 (data_env)
├── numpy 1.20.0
├── django 4.0
└── ...
```

### Library Purposes

```python
# NumPy: Fast numerical operations
import numpy as np
arr = np.array([1, 2, 3])
result = arr * 2  # [2, 4, 6]

# Pandas: Data manipulation (like Excel in Python)
import pandas as pd
df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})

# Matplotlib: Create charts and graphs
import matplotlib.pyplot as plt
plt.plot([1, 2, 3])
plt.show()

# Scikit-learn: Machine learning algorithms
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier()
```

### Activation Script Explanation

**Windows `activate.bat`:**
```batch
@echo off
:: Adds virtual environment's Scripts folder to PATH
set "PATH=ml_env\Scripts;%PATH%"
:: Now "python" points to virtual env's python
```

**macOS/Linux `activate`:**
```bash
#!/bin/bash
# Adds virtual environment's bin folder to PATH
export PATH="$VIRTUAL_ENV/bin:$PATH"
# Now "python" points to virtual env's python
```

---

## 📝 Submission Requirements

### What to Submit (Choose Format A or B)

#### Format A: Jupyter Notebook (Recommended)

**File:** `Practical_1_Installation_Report.ipynb`

**Contents:**
1. **Markdown Cell:** Course info and your details
2. **Markdown Cell:** Learning outcomes completed
3. **Code Cell:** Python version check
4. **Code Cell:** Library imports
5. **Code Cell:** Verification tests (all 4 tests)
6. **Code Cell:** Create requirements.txt
7. **Markdown Cell:** Screenshots of:
   - Terminal showing `pip list`
   - Jupyter running
   - Successful test outputs
8. **Markdown Cell:** Challenges faced and solutions
9. **Markdown Cell:** Conclusions

#### Format B: PDF Report

**File:** `Practical_1_Installation_Report.pdf`

**Sections:**
1. Cover page (Name, Date, Course, Practical)
2. Objectives & Learning Outcomes
3. Step-by-step procedure with screenshots
4. Code used for testing
5. Output screenshots
6. Troubleshooting if any
7. Conclusion
8. Appendix (requirements.txt content)

---

## 🎬 Quick Start Checklist

- [ ] Download Python 3.11
- [ ] Install Python (with PATH checked)
- [ ] Open terminal/command prompt
- [ ] Create virtual environment: `python -m venv ml_env`
- [ ] Activate virtual environment
- [ ] Upgrade pip: `pip install --upgrade pip`
- [ ] Install NumPy: `pip install numpy`
- [ ] Install Pandas: `pip install pandas`
- [ ] Install Matplotlib: `pip install matplotlib`
- [ ] Install Scikit-learn: `pip install scikit-learn`
- [ ] Install Jupyter: `pip install jupyter`
- [ ] Run all verification tests
- [ ] Create requirements.txt
- [ ] Test Jupyter Notebook launch
- [ ] Prepare submission

**Total Time:** 45 minutes

---

## 📚 Additional Resources

### Official Documentation
- Python: https://docs.python.org/3/
- NumPy: https://numpy.org/doc/
- Pandas: https://pandas.pydata.org/docs/
- Matplotlib: https://matplotlib.org/stable/contents.html
- Scikit-learn: https://scikit-learn.org/stable/documentation.html

### Video Tutorials
- Python Installation: [YouTube - Python Installation Guide]
- Virtual Environments: [YouTube - Python venv Tutorial]
- Jupyter Notebook: [YouTube - Jupyter Notebook Tutorial]

### Common Issues Forum
- Stack Overflow: Tag your question with `python` and `installation`
- Official Issue Trackers on GitHub

---

## ✨ Pro Tips

1. **Always use virtual environments** for every project
2. **Keep requirements.txt updated** for reproducibility
3. **Document your setup process** for future reference
4. **Use meaningful variable names** in your code
5. **Add comments** to explain your code
6. **Test regularly** during development
7. **Google the error message** before asking for help
8. **Use version control** (Git) to track changes

---

**Last Updated:** December 8, 2025  
**Course Code:** 316316 - Machine Learning  
**Practical:** 1 of 15  
**Duration:** 2 Hours
