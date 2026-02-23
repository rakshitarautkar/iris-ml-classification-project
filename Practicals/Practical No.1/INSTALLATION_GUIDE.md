# PRACTICAL 1: Installation of IDE with Necessary Libraries

## Course Information
- **Course Code:** 316316
- **Course Title:** Machine Learning
- **Semester:** 6th
- **Practical Duration:** 2 Hours
- **Learning Outcome Code:** LLO 1.1

---

## Learning Outcomes (Practical Level)

After completing this practical, students will be able to:

1. **Install and configure Python** on their system
2. **Set up an IDE or Jupyter environment** for Machine Learning development
3. **Install and verify essential ML libraries** (NumPy, Pandas, Matplotlib, Scikit-learn)
4. **Create and execute a simple Python script** to test the installation
5. **Troubleshoot common installation issues** and understand dependency management

---

## Pre-Practical Requirements

1. **Administrative access** to your computer
2. **Internet connectivity** for downloading packages
3. **At least 2-3 GB of free disk space**
4. **Basic understanding of command line/terminal**
5. **Patience** – installations can take several minutes

---

## QUICK INSTALLATION (macOS/Linux)

### Step 1: Create Project Directory
```bash
cd ~
mkdir ML_Course
cd ML_Course
```

### Step 2: Create Virtual Environment
```bash
python3 -m venv ml_env
source ml_env/bin/activate
```

### Step 3: Install All Libraries
```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Step 4: Verify Installation
```bash
python test_installation.py
```

### Step 5: Launch Jupyter
```bash
jupyter notebook
```

---

## DETAILED INSTALLATION STEPS

### Part 1: Python Installation

#### Windows
1. Visit: https://www.python.org/downloads/
2. Download Python 3.11 or 3.12
3. Run the `.exe` file
4. **CHECK:** "Add Python to PATH" ✓
5. Click "Install Now"
6. Verify: Open Command Prompt and type `python --version`

#### macOS
1. Visit: https://www.python.org/downloads/
2. Download the `.pkg` file
3. Run installer and follow steps
4. Verify: Open Terminal and type `python3 --version`

#### Linux (Ubuntu/Debian)
```bash
sudo apt-get update
sudo apt-get install python3 python3-pip
python3 --version
```

---

### Part 2: Setting Up Development Environment

#### Option A: Using Anaconda (Recommended for Beginners)

**Download & Install:**
1. Visit: https://www.anaconda.com/download
2. Download Anaconda Individual Edition
3. Run the installer for your OS
4. Follow the installation wizard

**Verify Installation:**
```bash
conda --version
```

#### Option B: Using Python Virtual Environment (Recommended for Advanced Users)

**Create Environment:**
```bash
# macOS/Linux
python3 -m venv ml_env
source ml_env/bin/activate

# Windows
python -m venv ml_env
ml_env\Scripts\activate
```

You should see `(ml_env)` prefix in your terminal after activation.

**Deactivate Environment:**
```bash
deactivate
```

---

### Part 3: Installing Essential Libraries

### For Anaconda Users:
```bash
conda install numpy pandas matplotlib scikit-learn jupyter
```

### For Virtual Environment Users:
```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Individual Library Installation:
```bash
pip install numpy        # Numerical computing
pip install pandas       # Data manipulation
pip install matplotlib   # Data visualization
pip install scikit-learn # Machine learning
pip install jupyter      # Interactive notebooks
```

---

### Part 4: Verification

Run the provided `test_installation.py` script:

```bash
python test_installation.py
```

**Expected Output:**
```
============================================================
Machine Learning Environment Verification
============================================================
✓ NumPy version: 1.24.x
✓ Pandas version: 2.0.x
✓ Matplotlib version: 3.7.x
✓ Scikit-learn version: 1.3.x
✓ Jupyter is installed
============================================================
Installation verification complete!
============================================================
```

---

### Part 5: Setting Up Jupyter Notebook

**Launch Jupyter:**
```bash
jupyter notebook
```

**What happens:**
- Your default browser opens automatically
- You see a file browser at `http://localhost:8888`
- A local server starts running

**Create First Notebook:**
1. Click "New" → "Python 3"
2. Name it `ML_Test.ipynb`
3. Run the test code (see below)

**Test Jupyter with Code:**
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import __version__

print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)
print("Matplotlib version:", plt.matplotlib.__version__)

# Create a simple plot
x = np.linspace(0, 10, 100)
y = np.sin(x)

plt.figure(figsize=(10, 6))
plt.plot(x, y)
plt.title('Test Plot - Machine Learning Environment')
plt.xlabel('X axis')
plt.ylabel('Sin(x)')
plt.grid(True)
plt.show()
```

Press **Shift + Enter** to execute the cell.

---

## Troubleshooting

### Issue: "Python is not recognized"
**Solution:** Reinstall Python and check "Add Python to PATH"

### Issue: "pip: command not found"
**Solution:** Use `python -m pip` instead
```bash
python -m pip install numpy
```

### Issue: "ModuleNotFoundError: No module named 'numpy'"
**Solution:** Install the missing package
```bash
pip install numpy
```

### Issue: Port 8888 already in use
**Solution:** Use a different port
```bash
jupyter notebook --port 8889
```

### Issue: Slow installation
**Solution:** Use an alternative PyPI mirror
```bash
pip install -i https://mirrors.aliyun.com/pypi/simple/ numpy
```

---

## Best Practices

1. **Always use a virtual environment** to avoid conflicts
2. **Create a `requirements.txt`** for reproducibility:
   ```bash
   pip freeze > requirements.txt
   ```
3. **Document your work** with comments
4. **Version control** using Git:
   ```bash
   git init
   git add .
   git commit -m "Initial ML environment"
   ```

---

## Assessment Criteria

### Process (60%)
- Followed installation steps properly
- Understood each component installed
- Ran verification tests
- Documented the process

### Product (40%)
- All libraries installed successfully
- Environment is functional
- Test script runs without errors
- Can create and run Jupyter notebooks

---

## Useful Commands

```bash
# Check versions
python --version
pip --version
jupyter --version

# List installed packages
pip list

# Create requirements file
pip freeze > requirements.txt

# Install from requirements file
pip install -r requirements.txt

# Upgrade pip
pip install --upgrade pip

# Uninstall package
pip uninstall package_name
```

---

## Resources

- Python: https://www.python.org/
- NumPy: https://numpy.org/
- Pandas: https://pandas.pydata.org/
- Matplotlib: https://matplotlib.org/
- Scikit-learn: https://scikit-learn.org/
- Jupyter: https://jupyter.org/
- Anaconda: https://www.anaconda.com/

---

**Ready to start Machine Learning!** 🚀

For Practical 2, we'll use these tools to work with real datasets.
