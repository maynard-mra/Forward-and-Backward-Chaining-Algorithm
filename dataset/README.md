# Dataset and attribution

Barry Becker and Ronny Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository. Licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The tracked `adult.data` file is the unmodified [UCI download](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data). SHA-256:

```
5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d
```

The pipeline generates untracked `adult_cleaned.csv`, `adult_train.csv`, and `adult_test.csv` from that file. It drops exact duplicates, replaces selected missing-value markers with `Unknown`, creates symbolic bins, and makes a deterministic stratified split. The generated `adult_test.csv` is not the separate file named `adult.test` distributed by UCI.
