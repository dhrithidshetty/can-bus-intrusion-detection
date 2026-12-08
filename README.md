# CAN Bus Intrusion Detection

A Python project that detects and classifies denial-of-service (DoS), fuzzing, and impersonation in automotive Controller Area Network (CAN) traffic. The project compares four classifiers, measures how much performance is retained with fewer input features, and tests how detection changes when the target recording is excluded from training.

## Feature selection

Five features selected on validation achieved **0.9829 macro-F1** on a chronological four-class test, compared with **0.9832** using all 13 engineered features. Feature ranking used the first 50% of each recording, feature count was selected on the next 20%, and the selected subset and full feature set were evaluated on the final 30%.

![Validation and test macro-F1 by feature count](figs/15_feature_selection.png)

## Held-out recording evaluation

For each attack, both protocols excluded the target attack’s positive frames from training and evaluated the same target test frames. One protocol excluded the entire target recording from model fitting. The other included early normal-labelled frames from that recording. Both calibrated their alert thresholds on normal frames from other recordings.

| Held-out attack | Target normal frames used in training | Recall | False-positive rate on target test | False-positive rate on reserved clean traffic |
|---|---|---:|---:|---:|
| DoS | No | 0.00% | 0.00% | 0.00% |
| DoS | Yes | 0.00% | 0.00% | 0.00% |
| Fuzzing | No | 99.997% | 27.81% | 5.18% |
| Fuzzing | Yes | 11.08% | 1.86% | 4.07% |
| Impersonation | No | 0.00% | 0.00% | 0.00% |
| Impersonation | Yes | 0.00% | 0.00% | 0.00% |

*Random forest results. The reserved clean segment contains 710,820 frames.*

The fuzzing detector achieved nearly complete recall when the entire target recording was excluded, but flagged **36,824 clean frames**. For impersonation, average precision rounded to **1.0000** under both protocols, yet recall was **zero** at the calibrated thresholds. These results show why recall and false positives at the chosen operating threshold matter alongside ranking metrics.

![Random forest recall by held-out recording protocol](figs/16_recording_holdout.png)

## Dataset

The project uses the [IEEE DataPort CAN intrusion dataset](https://doi.org/10.21227/24m9-a446). The raw captures are available from the dataset provider. Download the four recordings and place them in the repository root with these filenames:

- `Attack_free_dataset.txt`
- `DoS_attack_dataset.txt`
- `Fuzzy_attack_dataset.txt`
- `Impersonation_attack_dataset.txt`

## Reproduce the main results

From the repository root:

```bash
python -m pip install -r requirements.txt

python step1_parse.py
python step6_fuzzy_label.py
python step9_imp_features.py
python step11_build_all.py

python step15_feature_selection.py
python step17_recording_holdout.py
```

The last two scripts generate `feature_selection_results.csv`, `recording_holdout_results.csv`, and the plots shown above. To reproduce the full multiclass comparison, run `python step12_multiclass.py` after Step 11.

## Limitations

Attack labels are derived from capture-specific rules. The dataset has one recording per attack type, so holding out a target recording also holds out that attack type. A second independently labelled recording of the same attack would allow a separate test of generalization across recordings.
