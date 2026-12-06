# Reproduction notes

- Input: UCI's `adult.data` (32,561 rows), not the separate UCI `adult.test` file.
- Preprocessing: remove 24 exact duplicates, map missing categorical values to `Unknown`, bin age, working hours and capital gain, then split by income class using seed 42. The new holdout contains 6,508 of the 32,537 deduplicated rows.
- Forward-chaining holdout: 751 true positives, 4,700 true negatives, 240 false positives and 817 false negatives.
- Backward chaining at 0.70: 795 true positives, 4,668 true negatives, 272 false positives and 773 false negatives. The program also prints results at 0.75, 0.85 and 0.90.
- Counts in the rule-match output overlap when multiple rules match the same record. They are not additive feature contributions.
- The original diagnostic check counters use different definitions: forward chaining counts the listed conditions of each candidate rule, while backward chaining counts the conditions it actually visits. Treat them as implementation diagnostics, not as an apples-to-apples efficiency measure. Figure 5 uses the original counters and compares backward chaining at cutoff 0.75. Wall-clock latency varies with machine and run.
- The files in `figures/` are generated outputs. Word does not automatically update embedded figures when those files are regenerated.

The experiment compares the two implemented systems and their decision policies, not chaining direction in isolation. The data describe a historical benchmark and are not a basis for deploying an income classifier.
