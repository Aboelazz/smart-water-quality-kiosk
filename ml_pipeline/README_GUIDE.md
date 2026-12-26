# AQUA-EDGE ML module

This folder contains the machine learning part of the AQUA-EDGE water quality kiosk. It trains three models that predict whether a water sample is potable (1) or not (0) from the three measurements the kiosk can actually take: pH, TDS and turbidity. Temperature is also measured, but it is only used to correct the other readings before prediction.

Two things to know before you open anything else. First, the 3,276-row baseline and the 52 local samples in `data/raw/` are generated data, marked as such in every row. The real Kaggle water potability file is in the same folder as a reference, and script 01 can train on it if you pass it with `--baseline`. Second, these sensors say nothing about bacteria or viruses. "Potable" here means the sample passes the chemical and physical limits in Egyptian Decree 458/2007. It is not a microbiological safety certificate.

## Run it

From inside this folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Pi: source .venv/bin/activate
pip install -r requirements.txt

python notebooks_or_scripts/01_data_preprocessing.py
python notebooks_or_scripts/02_train_and_compare.py
python notebooks_or_scripts/03_predict_sample.py --ph 7.4 --tds 320 --turbidity 0.6 --temp 25
```

Script 00 is only needed if you want to regenerate the raw data files. Scripts 01 and 02 rebuild everything under `data/processed/`, `models/` and `results/`. The random seed is fixed at 42, so rerunning them gives the same data split and the same metrics. `requirements.txt` pins the exact package versions used for the results below. On a Raspberry Pi you may need to relax a pin if there is no build for your Python version; the code only uses long-stable APIs.

## Results from the last run

The best model is picked by mean F1 from 5-fold cross-validation on the training split. The test split is only used once, after that choice. Logistic Regression won this time. Its fitted file is about 2 KB, against about 25 MB for Random Forest, which helps on the Raspberry Pi 5 the kiosk runs on.

| Model | CV F1 (mean ± std) | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.779 ± 0.051 | 0.797 | 0.808 | 0.866 |
| Decision Tree | 0.769 ± 0.063 | 0.779 | 0.794 | 0.835 |
| Logistic Regression | 0.803 ± 0.038 | 0.804 | 0.828 | 0.880 |

Full numbers, including precision and recall, are in `results/model_comparison.csv`. `results/model_comparison.md` explains the result in words. A model that always guessed the majority class would get about 0.56 accuracy on this test split and an F1 of 0, so the table above is well above that floor.

## Folder map

```text
ml_pipeline/
  README_GUIDE.md        this file
  requirements.txt       Python packages needed to run the scripts
  data/
    DATA_DICTIONARY.md   what every column means
    raw/                 input CSV files, before cleaning
    processed/           cleaned data written by script 01
  notebooks_or_scripts/
    00_generate_data.py        regenerates the raw CSV files
    01_data_preprocessing.py   filters, corrects and splits the data
    02_train_and_compare.py    trains the three models and writes results
    03_predict_sample.py       predicts one new sample
  models/                trained models (.joblib) and model_metadata.json
  results/               comparison tables, demo predictions and plots
  docs/
    EVALUATOR_QA.md      questions an evaluator is likely to ask, with answers
```

Nothing in `data/processed/`, `models/` or `results/` needs editing by hand. Delete any of them and rerunning scripts 01 and 02 recreates them.

## Live kiosk (Pi 5)

The deployed model also runs live on the Raspberry Pi 5 edge node
(`pi_edge/ml_predict.py`, using the same weights — no pandas needed on
the Pi). Each sensor cycle: median of 15 samples → temperature
compensation to 25 °C → Logistic Regression prediction → Decree 458/2007
filter class. The result is sent with every reading to the dashboard, and
the LCD shows the verdict. If the model file is missing, the kiosk falls
back to the Decree rules alone.

## How the pipeline works

Script 01 reads the two raw files (3,276 baseline rows plus 52 local rows, 3,328 in total), sorts readings by site and time, and applies a median filter with a window of 5 consecutive readings from the same site. The median is used instead of the mean because a single bad reading, for example a pH spike to 11.2 between readings of 7.4, should be ignored rather than averaged in.

It then corrects pH and TDS to 25 °C. Conductivity, and therefore the TDS inferred from it, rises by about 2% per degree, so TDS is divided by `1 + 0.02 × (T − 25)`. The pH correction uses the usual slope approximation around pH 7: `pH + 0.003 × (T − 25) × (7 − pH)`. Turbidity is not corrected, since temperature has little effect on it in this range. If the temperature reading itself is missing, that row is left uncorrected instead of inventing a temperature.

Script 01 also adds a rule-based band from Decree 458/2007: potable means pH between 6.5 and 8.5, TDS at most 1000 mg/L and turbidity at most 1 NTU. One moderate miss gives borderline, and a severe miss or two moderate misses give unsafe. This is the same kind of check the dashboard shows, and script 03 prints it next to the model prediction.

The data is then split with `StratifiedGroupKFold`. Readings from one site are similar to each other, so if the same site appeared in both the training and test data the score would look better than it really is. Grouped splitting keeps each site on one side only, while stratification keeps the share of potable samples about the same in both parts. The result is 2,762 training rows from 25 groups and 566 test rows from 7 groups, with no group in both. `data/processed/preprocessing_summary.json` records the counts.

Careful readers may ask why imputation and scaling are not done in script 01. They are inside the scikit-learn pipelines in script 02, so they are fitted on training folds only during cross-validation. Filling missing values with statistics from the whole dataset before splitting would leak test information into training.

Script 02 trains three models on the corrected pH, TDS and turbidity. Random Forest is an ensemble of 300 trees. Decision Tree is a single tree limited to depth 8, which makes it easy to explain. Logistic Regression is a linear model, with scaling, because it needs the features on comparable scales. The other columns in the Kaggle-style raw file (Hardness, Chloramines, and so on) are not used. The kiosk cannot measure them, so a model that needed them could not run on the Pi.

Each model is saved as a full pipeline, preprocessing included, so script 03 can load a file and predict directly. `models/model_metadata.json` stores the chosen model, its settings, the CV and test scores, the thresholds and the compensation constants.

## Predicting a new sample

Script 03 takes one reading, or the median of repeated readings if you pass lists:

```bash
python notebooks_or_scripts/03_predict_sample.py --ph 7.4 --tds 320 --turbidity 0.6 --temp 25
python notebooks_or_scripts/03_predict_sample.py --ph-list 7.3,7.4,11.2,7.5,7.4 --tds-list 310,325,980,318,322 --turbidity-list 0.5,0.7,4.9,0.6,0.6 --temp 27
python notebooks_or_scripts/03_predict_sample.py --model "Random Forest" --ph 7.4 --tds 320 --turbidity 0.6
python notebooks_or_scripts/03_predict_sample.py
```

The output shows the model prediction and its probability, the Decree 458/2007 check for each sensor, a filtration suggestion, and the three training samples closest to the new one. Running it with no arguments asks for the readings interactively.

## Using other data

To train on the real Kaggle file instead of the generated baseline:

```bash
python notebooks_or_scripts/01_data_preprocessing.py --baseline data/raw/kaggle_water_potability_3276_reference.csv
python notebooks_or_scripts/02_train_and_compare.py
```

Kaggle has no temperature or site columns. Script 01 sets the temperature to the 25 °C reference and groups rows into blocks of 137, and it prints a warning when it does that. Scores from the three kiosk sensors alone are weak on that file (Random Forest ROC-AUC about 0.53 when we tested it), because its potability label depends on measurements the kiosk does not take. That is a property of the dataset, not a bug in the pipeline.

To use readings collected from the Pi, save them as a CSV with the columns listed in `data/DATA_DICTIONARY.md` (group_id is the site name, potability is your 0/1 reference label) and pass it to script 01:

```bash
python notebooks_or_scripts/01_data_preprocessing.py --local path/to/your_pi_log.csv
python notebooks_or_scripts/02_train_and_compare.py
```

## Limits and next steps

The baseline data is generated, so the model should be retrained once enough labelled readings have been collected from the real device. That is a data change, not a code change.

The sensors cannot detect bacteria, viruses or most chemicals. A "potable" prediction only covers pH, TDS and turbidity, and the kiosk wording should always say so.

Median filtering removes short spikes but not slow drift. The ADS1115 and the probes will still need recalibration from time to time.

On the test split, the chosen model called 59 unsafe samples potable and 52 potable samples unsafe. The first kind of error is the one to worry about for drinking water. If that matters more than overall accuracy, the probability threshold used for the prediction can be raised above 0.5. `docs/EVALUATOR_QA.md` Q11 discusses this.

The dashboard for the kiosk is at https://smart-water-quality-kiosk.vercel.app/. The rule band in script 01 follows the same Decree 458/2007 limits used there, so the two can be compared directly.
