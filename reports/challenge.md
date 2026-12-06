# Challenge Extension: Version 1.1

Author: Tariq Hussain

## Selection methodology

Twelve Optuna trials, capped at eight epochs, used synthetic validation incidents only. Trial 9 was the first highest-scoring trial. The winner was frozen before final retraining and candidate test evaluation.

## Real-test comparison

| Metric | v1.0 | v1.1 |
|---|---:|---:|
| precision | 0.5888 | 0.6596 |
| recall | 0.8950 | 0.9400 |
| f1 | 0.7103 | 0.7753 |
| events_detected | 6.0000 | 6.0000 |
| false_alarm_episodes | 11.0000 | 12.0000 |

Technical acceptance: FAIL

The main lab previously evaluated the real test split. Challenge hyperparameter selection did not use those results. The frozen candidate received one offline test evaluation before the required API canary checks.
