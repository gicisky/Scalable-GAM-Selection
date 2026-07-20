# Dataset and validation protocol

Raw datasets are intentionally excluded. Obtain them from their cited providers, preserve their licenses, and place prepared CSV files outside the repository. Samples are rows, features are columns, and the final column is the class label.

## Main 15-dataset stress-test suite

The final suite is: colon, SRBCT, Leukemia1, DLBCL, 9_Tumors, TOX-171, Brain_Tumor1, CNS, Arcene, Brain_Tumor_2, MLL, Lung, Prostate, Ovarian, and CrohnDisease. Candidate pools are rebuilt inside each outer-training fold; `p=1000`, with selected subset size `k=min(ceil(0.05d),200)`.

## Engineering datasets

- SECOM: 1,567 observations, 590 process variables, binary outcome;
- Steel Plates Faults: 1,941 observations, 27 predictors, seven classes;
- Gas Sensor Array Drift: 13,910 observations, 128 sensor-response features, six classes.

The Gas Sensor experiment uses the batch-aware definitions in `configs/gas_sensor_batch_splits.json`. Random stratified splitting must not replace this drift-aware protocol when reproducing the manuscript result.

## Leakage prevention

All scaling, missing-value filtering, variance filtering, relevance estimation, candidate-pool membership, graph construction, sparse-neighbor retention, LSH pairs, and subset search are fitted inside each outer training fold. Only the fitted transformation is applied to the held-out fold.
