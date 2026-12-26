# Q-learning-guided WOA for BiLSTM hyperparameter tuning: year-ahead load forecasting

Code and run records for a comparison of Q-WOA, WOA, GA, PSO, random search, TPE and default
hyperparameters (six independent runs, ten-seed ensembles, split-conformal intervals).

## Contents
| Path | Content |
|---|---|
| `code/qwoa_load_experiment_v4.py` | Experiment (search, training, intervals) |
| `code/pilot_crossyear.py` | Reversed-fold (train 2020, validate 2019) re-evaluation |
| `code/summarize_results.py` | Summary of result folders |
| `code/make_main_table.py` | Point-accuracy summary from the run records |
| `results/runs/results_all.jsonl` | One record per network, strategy and run (54) |
| `results/runs/preds/` | 2021 forecasts, observed load and calibration scores |
| `results/pilot/` | Reversed-fold results |

## Reproduce the summary table
    python code/make_main_table.py

## Paired tests (Wilcoxon, Diebold-Mariano)
    python code/summarize_results.py results/runs

## Re-run the experiment
The script needs `stage_tune.npz` and `stage_final.npz` in the `--prep` folder. These hold the
processed load data and are not distributed here. Example (Kaggle, GPU T4):

    pip install -r requirements.txt
    python code/qwoa_load_experiment_v4.py --preset final --networks BiLSTM \
        --methods QWOA,WOA,GA,PSO,RS,TPE,DEFAULT,QWOA_eps1 --first-run 0 --runs 6 --final-seeds 10 \
        --prep prep_out --out results_new

The LSTM ablation uses `--networks LSTM --methods QWOA`. GPU training is not bit-wise deterministic,
so a re-run may differ slightly from the recorded values.

## Data
Hourly load 2019–2021, derived from https://doi.org/10.17632/fdfftr3tc2.1 (CC BY 4.0).
