# Forward and backward chaining on UCI Adult

This experiment compares two rule-based income classifiers on the same holdout from the UCI Adult dataset. Forward chaining starts from known facts and retains the first income conclusion. Backward chaining evaluates rules for income above $50,000 and combines their certainty factors. The evaluation compares backward-chaining cutoffs of 0.70, 0.75, 0.85, and 0.90.

## Reproduce the experiment

Use Python 3.14 and run these commands from the repository root in Windows PowerShell.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe data-preprocessing.py
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe visualization.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, use `python3.14 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

Preprocessing creates a 26,029-row training split and a 6,508-row test split using seed 42. Evaluation prints classification results, inference measurements, and rule-match counts. The visualisation command generates six PNGs in `figures/`. See the [reproduction notes](docs/reproduction.md) for expected results and metric definitions.

## Data source

The experiment uses the 32,561 records in `adult.data`. The dataset is distributed under CC BY 4.0. [UCI Adult dataset](https://doi.org/10.24432/C5XW20) · [License](https://creativecommons.org/licenses/by/4.0/) · [Dataset notes](dataset/README.md)
