# Data Analysis Project

Analysis of the breast cancer dataset (`breast_cancer/data.csv`) in the Jupyter notebook `data_analysis_project.ipynb`, using pandas, scikit-learn and PyTorch.

## Requirements

- Python 3.11 (download from [python.org](https://www.python.org/downloads/))
- The packages listed in `requirements.txt`

## Setting up the local environment

The commands below are for PowerShell on Windows and are run from the project folder.

### 1. Create a virtual environment

```powershell
py -3.11 -m venv .venv
```

### 2. Activate it

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell reports that running scripts is disabled, allow it for your user once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 3. Install the dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, the default `torch` package from pip is the CPU version, so no extra index URL is needed.

