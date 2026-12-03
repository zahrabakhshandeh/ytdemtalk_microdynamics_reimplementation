# Protocol A (orig_split train/test): Table 1 format, paper vs ours

Test split: 26 clips (9 dementia clips / 8 persons, 17 controls). Training split: 168 clips (88 dementia / 14 persons, 80 controls); the model is fit on all of them. Temperature and threshold (Youden J) are fit on person-grouped out-of-fold predictions (5 folds), so every training person is used once for calibration.

| Method | | AUROC | AP | F1 | Acc | Thr |
|---|---|---|---|---|---|---|
| Stats+PCA+RF | paper | 0.953 | 0.961 | 0.851 | 0.857 | 0.636 |
| | **ours** | **0.853** | **0.714** | **0.200** | **0.692** | **0.510** |
| Stats+PCA+GBDT | paper | 0.893 | 0.925 | 0.844 | 0.846 | 0.522 |
| | **ours** | **0.784** | **0.593** | **0.632** | **0.731** | **0.485** |
| Stats+PCA+ADA | paper | 0.902 | 0.919 | 0.741 | 0.769 | 0.690 |
| | **ours** | **0.627** | **0.514** | **0.400** | **0.654** | **0.507** |

Extended metrics (ours, test split; paper values where reported):

| Method | AUROC [95% CI] | AP [95% CI] | AUROC CI, person-cluster | recall | specificity | ECE | Brier | TN FP FN TP | T | PCA dims | OOF AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stats+PCA+RF (paper) | 0.953 [0.912, 0.984] | 0.961 [0.928, 0.986] | - | 0.771 | 0.953 | 0.268 | 0.168 | (2 FP) | - | - | - |
| Stats+PCA+RF | 0.853 [0.686, 0.974] | 0.714 [0.513, 0.960] | [0.691, 0.978] | 0.111 | 1.000 | 0.183 | 0.244 | 17 0 8 1 | 20.00 | 10 | 0.509 |
| Stats+PCA+GBDT | 0.784 [0.595, 0.941] | 0.593 [0.435, 0.908] | [0.588, 0.941] | 0.667 | 0.765 | 0.166 | 0.235 | 13 4 3 6 | 20.00 | 10 | 0.541 |
| Stats+PCA+ADA | 0.627 [0.373, 0.856] | 0.514 [0.347, 0.827] | [0.373, 0.853] | 0.333 | 0.824 | 0.139 | 0.241 | 14 3 6 3 | 4.15 | 10 | 0.538 |

RF run-to-run spread (seeds 0-9; each seed redraws the out-of-fold split and the RF random_state): AUROC 0.820 +- 0.015 [0.804-0.837], AP 0.681 +- 0.036 [0.622-0.733], F1 0.548 +- 0.092 [0.429-0.727], Acc 0.708 +- 0.032 [0.654-0.769], thr 0.498 +- 0.037 [0.444-0.548]
Person-level test AUROC (mean probability per person): RF 0.860, GBDT 0.772, ADA 0.625 (n = {'dementia': 8, 'control': 17})

Per-channel ablation on TEST (RF; as in the paper's Fig. 7; test-set analysis, not for model selection):

| removed     |   test_AUROC_seed42 |   test_AUROC_mean10 |   test_AUROC_sd10 |   val_AUROC_seed42 |   drop_vs_full_seed42 |   drop_vs_full_mean10 |
|:------------|--------------------:|--------------------:|------------------:|-------------------:|----------------------:|----------------------:|
| none (full) |               0.853 |               0.82  |             0.015 |              0.509 |                 0     |                 0     |
| blink       |               0.778 |               0.799 |             0.021 |              0.482 |                 0.075 |                 0.021 |
| eyelid      |               0.85  |               0.837 |             0.015 |              0.572 |                 0.003 |                -0.017 |
| mouth       |               0.673 |               0.675 |             0.027 |              0.435 |                 0.18  |                 0.145 |
| brow        |               0.791 |               0.772 |             0.015 |              0.404 |                 0.062 |                 0.048 |
| gaze        |               0.817 |               0.811 |             0.011 |              0.523 |                 0.036 |                 0.009 |
| head        |               0.869 |               0.888 |             0.015 |              0.49  |                -0.016 |                -0.069 |

Excluded clips (< min windows): L7ESquhxFeM (dementia, P06, test, 0 win), SOlXTTqW2kA (dementia, P16, train, 1 win), zZp4R12V184 (Normotypical, P42, train, 0 win), q5gl8hmG5AY (Normotypical, P45, train, 0 win), mmQcX6HpCGs (Normotypical, P72, train, 2 win)