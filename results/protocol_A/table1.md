# Protocol A (orig_split train/test): Table 1 format, paper vs ours

Test split: 26 clips (9 dementia clips / 8 persons, 17 controls). Validation part of train: 58 clips (45 dementia / 5 persons, 13 controls). Fit part: 110 clips. Threshold = Youden J on the validation part, after temperature scaling.

| Method | | AUROC | AP | F1 | Acc | Thr |
|---|---|---|---|---|---|---|
| Stats+PCA+RF | paper | 0.953 | 0.961 | 0.851 | 0.857 | 0.636 |
| | **ours** | **0.817** | **0.717** | **0.621** | **0.577** | **0.485** |
| Stats+PCA+GBDT | paper | 0.893 | 0.925 | 0.844 | 0.846 | 0.522 |
| | **ours** | **0.712** | **0.589** | **0.571** | **0.654** | **0.481** |
| Stats+PCA+ADA | paper | 0.902 | 0.919 | 0.741 | 0.769 | 0.690 |
| | **ours** | **0.837** | **0.776** | **0.632** | **0.731** | **0.499** |

Extended metrics (ours, test split; paper values where reported):

| Method | AUROC [95% CI] | AP [95% CI] | AUROC CI, person-cluster | recall | specificity | ECE | Brier | TN FP FN TP | T | PCA dims | val AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stats+PCA+RF (paper) | 0.953 [0.912, 0.984] | 0.961 [0.928, 0.986] | - | 0.771 | 0.953 | 0.268 | 0.168 | (2 FP) | - | - | - |
| Stats+PCA+RF | 0.817 [0.634, 0.948] | 0.717 [0.510, 0.919] | [0.634, 0.963] | 1.000 | 0.353 | 0.257 | 0.243 | 6 11 0 9 | 20.00 | 10 | 0.662 |
| Stats+PCA+GBDT | 0.712 [0.497, 0.883] | 0.589 [0.398, 0.837] | [0.506, 0.904] | 0.667 | 0.647 | 0.140 | 0.237 | 11 6 3 6 | 20.00 | 10 | 0.699 |
| Stats+PCA+ADA | 0.837 [0.653, 0.967] | 0.776 [0.584, 0.948] | [0.652, 0.985] | 0.667 | 0.765 | 0.226 | 0.247 | 13 4 3 6 | 20.00 | 10 | 0.601 |

RF run-to-run spread (random_state 0-9, same split/settings): AUROC 0.769 +- 0.018 [0.742-0.794], AP 0.652 +- 0.020 [0.617-0.675], F1 0.596 +- 0.021 [0.552-0.621], Acc 0.542 +- 0.022 [0.500-0.577], thr 0.484 +- 0.001 [0.482-0.485]
Person-level test AUROC (mean probability per person): RF 0.853, GBDT 0.735, ADA 0.868 (n = {'dementia': 8, 'control': 17})

Per-channel ablation on TEST (RF; as in the paper's Fig. 7; test-set analysis, not for model selection):

| removed     |   test_AUROC_seed42 |   test_AUROC_mean10 |   test_AUROC_sd10 |   val_AUROC_seed42 |   drop_vs_full_seed42 |   drop_vs_full_mean10 |
|:------------|--------------------:|--------------------:|------------------:|-------------------:|----------------------:|----------------------:|
| none (full) |               0.817 |               0.769 |             0.018 |              0.662 |                 0     |                 0     |
| blink       |               0.791 |               0.784 |             0.012 |              0.66  |                 0.026 |                -0.015 |
| eyelid      |               0.797 |               0.794 |             0.011 |              0.726 |                 0.02  |                -0.025 |
| mouth       |               0.716 |               0.709 |             0.024 |              0.626 |                 0.101 |                 0.06  |
| brow        |               0.641 |               0.646 |             0.013 |              0.517 |                 0.176 |                 0.123 |
| gaze        |               0.824 |               0.808 |             0.012 |              0.653 |                -0.007 |                -0.039 |
| head        |               0.732 |               0.771 |             0.019 |              0.531 |                 0.085 |                -0.002 |

Excluded clips (< min windows): L7ESquhxFeM (dementia, P06, test, 0 win), SOlXTTqW2kA (dementia, P16, train, 1 win), zZp4R12V184 (Normotypical, P42, train, 0 win), q5gl8hmG5AY (Normotypical, P45, train, 0 win), mmQcX6HpCGs (Normotypical, P72, train, 2 win)