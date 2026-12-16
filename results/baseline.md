# AgeClassifier validation baseline

The RTX 5060 Laptop GPU completed 33 of a maximum 100 epochs in 26.74 seconds
of training, validation and checkpoint handling. The selection rule restored
epoch 23 after ten epochs without a validation MAE improvement exceeding
0.01 years. Each strict minimum was eligible for selection. The training run
used float32, a learning rate of 0.001, batches of 32 and seed 42.

Of 9,097 files, 177 duplicate or conflicting records were excluded, including
all examples from 57 conflicting image groups. The remaining 8,920 inputs were
split by age range into 6,244 training, 1,338 validation and 1,338 test images.
Exact normalized input duplicates cannot cross partitions. No reliable person
IDs were available. Multiple photos of a person could cross partitions.

## Model selection

| Epoch | Training MAE | Validation MAE | Gap (years) |
| --- | ---: | ---: | ---: |
| 23 (selected) | 6.31 | 10.21 | 3.89 |
| 30 | 4.86 | 12.04 | 7.18 |
| 33 (stopped) | 4.29 | 10.88 | 6.59 |

The training metric averages batches during updates. Validation measures
frozen weights at epoch end. Validation MAE improved overall but fluctuated,
including a rise to 15.30 at epoch 31. Training MAE fell after epoch 23
while validation failed to set a new minimum. This supports overfitting
and some instability. There is no clear evidence that more epochs would help.
The earlier 30-epoch run reported 3.24 training and 9.06 test MAE on a
different two-way split without this duplicate filtering. Its test score
cannot establish a gain or regression for the present model.

![Training and validation MAE](../plots/training_mae.png)

## Selected model on held-out faces

MAE was 10.16 years, median absolute error 6.81 years and RMSE 14.30 years.
MSE was 204.61 years squared and R-squared was 0.633. The signed mean of
+0.70 years conceals large opposing errors. Within 1, 3, 5 and 10 years,
respectively, the proportions were 8.82%, 23.99%, 38.94% and 63.15%.

| Actual years | Faces | MAE | RMSE | Signed mean | Within 5 years |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0-12 | 154 | 9.16 | 14.02 | +8.66 | 52.60% |
| 13-19 | 172 | 9.64 | 14.39 | +7.98 | 41.86% |
| 20-29 | 354 | 8.44 | 12.17 | +5.05 | 44.63% |
| 30-39 | 57 | 7.39 | 9.38 | -1.27 | 38.60% |
| 40-49 | 213 | 10.08 | 13.05 | -1.61 | 35.21% |
| 50-59 | 0 | unavailable | unavailable | unavailable | unavailable |
| 60-69 | 194 | 12.33 | 15.75 | -4.16 | 27.84% |
| 70+ | 194 | 13.32 | 18.45 | -12.05 | 30.41% |

![Errors by group](../plots/age_group_performance.png)

The dataset starts at age 6 and lacks ages 21-24, 31-41 and 49-59.
In particular, the 30-39 result describes age 30 alone. The observed
overestimation of younger people and underestimation of older people
make a single aggregate score inadequate. Prioritize broader age coverage
and subject IDs. Use validation results for future decisions and reserve
a fresh independent test set for any revisions motivated by this report.
