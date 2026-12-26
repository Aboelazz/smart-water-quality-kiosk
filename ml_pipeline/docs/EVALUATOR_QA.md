# Questions an evaluator might ask

Working notes for presenting this module, with the numbers from the last run (`results/model_comparison.csv`). Logistic Regression was selected: CV F1 0.803 ± 0.038, test accuracy 0.804, test F1 0.828, test ROC-AUC 0.880. Random Forest: CV F1 0.779 ± 0.051, test ROC-AUC 0.866. Decision Tree: CV F1 0.769 ± 0.063, test ROC-AUC 0.835. The data is 3,276 generated baseline rows plus 52 local rows, split into 2,762 train rows (25 groups) and 566 test rows (7 groups).

### Q1. Is the data real or generated?

Generated, and labelled that way in the files. `baseline_3276_synthetic_kiosk.csv` was produced by `00_generate_data.py` from distributions built around the Decree 458/2007 limits, following the Kaggle potability layout. `local_sensor_52_samples.csv` is simulated local data in the same format a Pi log would have. The real Kaggle file is also in `data/raw/` as `kaggle_water_potability_3276_reference.csv`, and script 01 accepts it with `--baseline`.

We did test the Kaggle file first. With only pH, Solids as TDS, and turbidity, a Random Forest gets ROC-AUC about 0.53, and the median pH and turbidity of potable and non-potable rows are almost the same. Its `Solids` column averages about 22,000 ppm, which is not a drinking water TDS. A model trained that way could not be run from the kiosk sensors, so the saved models use the generated baseline plus the local rows. Real labelled Pi readings can replace the local file without any code change.

Everything is seeded at 42, so rerunning scripts 00 to 02 reproduces the same raw files and the same metrics. `requirements.txt` pins the package versions used, and `models/model_metadata.json` records the versions that actually ran.

### Q2. Why 3,276 plus 52 rows?

3,276 matches the size of the Kaggle baseline, so the scale is comparable. The 52 local rows come from 8 named sites and pull the model toward local conditions. The `source_dataset` column keeps the two sources apart in the combined file.

Do not claim results for the local data on its own. 52 rows show that the pipeline and the site grouping work. They are not enough for a separate local score.

### Q3. Why StratifiedGroupKFold?

Readings from the same site look alike. If a random split put some of a site's readings in train and the rest in test, the model would partly memorise the site and the test score would be flattered. `StratifiedGroupKFold` keeps each group on one side of every split and keeps the potable share roughly constant across folds. We use it for the train/test hold-out in script 01 and again for the 5-fold cross-validation inside the training data in script 02. The overlap check is an assertion in script 01, and the counts are in `data/processed/preprocessing_summary.json`.

### Q4. Why a median filter, and why a window of 5?

Analog readings from the ADS1115 occasionally spike because of electrical noise, bubbles or a loose contact. A centred rolling median over 5 consecutive readings from the same site removes a spike that lasts one or two readings and leaves real changes in place. Averaging would spread the spike into its neighbours, and deleting readings would leave gaps in the time series. Five is a common compromise: long enough to kill a spike, short enough not to lag behind a real change. On the live device the equivalent is the median of the most recent readings, which is what `--ph-list` and the other list options in script 03 do.

### Q5. How does the temperature compensation work?

Conductivity rises by roughly 2% per degree Celsius, and TDS is inferred from conductivity, so TDS readings are corrected to 25 °C with `TDS / (1 + 0.02 × (T − 25))`. For pH we use the standard slope approximation around the isopotential point at pH 7: `pH + 0.003 × (T − 25) × (7 − pH)`. Turbidity is left as the filtered value because temperature has little effect on it at drinking water ranges. If temperature is missing, the row is not corrected. The constants are also stored in `model_metadata.json`.

### Q6. Why only pH, TDS and turbidity? Kaggle has nine columns.

Those three, plus temperature for the correction, are what the kiosk measures. A model that needs Hardness or Chloramines cannot run on the Pi. The extra columns stay in the raw file so the layout matches Kaggle, but they are not features. The feature list is under `features_for_prediction` in `model_metadata.json`, and script 03 is the same prediction path the kiosk would use. The rule band from Decree 458/2007 is printed alongside the model output, so the dashboard check and the model verdict can be compared.

### Q7. Random Forest was the expected winner. Why did Logistic Regression win?

The selection rule was set before the test results were looked at: highest mean F1 in cross-validation on the training split. Logistic Regression scored 0.803 ± 0.038, Random Forest 0.779 ± 0.051 and Decision Tree 0.769 ± 0.063. It was also ahead on the test split.

Looking at `results/plots/sensor_distributions.png` explains most of it. Potability drops steadily as TDS and turbidity rise, which is close to a straight-line boundary, and that suits logistic regression. It also had the smallest spread between folds, and the fitted file is about 2 KB, which is convenient on a Pi. Random Forest was close behind. On noisier field data the ranking may change, and rerunning script 02 will pick whichever model scores best under the same rule. All three pipelines are saved, and script 03 can load any of them with `--model`.

### Q8. Is the accuracy just the majority class?

No. About 56% of the test rows are potable, so always answering "potable" gives an accuracy of about 0.56, an F1 of 0 and a ROC-AUC of 0.5. The selected model gives 0.804 accuracy, 0.828 F1 and 0.880 ROC-AUC. That is why the comparison table puts F1 and ROC-AUC next to accuracy instead of reporting accuracy alone. The combined data is 52.6% potable, so the imbalance is mild. All three models use balanced class weights.

### Q9. Where is leakage prevented?

In five places. The split is grouped, so no site is in both train and test. Imputation and scaling sit inside the pipelines, so cross-validation refits them on training folds only. Model selection uses cross-validation on the training split, and the test split is read once afterwards. The median filter only mixes readings within a group. The temperature correction is a per-row formula that uses no statistics from the dataset. Imputation and scaling are deliberately not done in script 01.

### Q10. Why is only Logistic Regression scaled?

Scaling only matters for models that use distances or coefficients. Logistic Regression converges better and its coefficients are comparable when the features are on similar scales. Decision trees split on thresholds, so rescaling changes nothing for them. Each pipeline therefore contains only the steps its model needs. The exact steps are listed in `model_metadata.json`.

### Q11. Which error is worse, calling unsafe water potable or the other way round?

Calling unsafe water potable. On the test split the selected model made 59 of the first kind and 52 of the second, as shown in `results/plots/confusion_matrices.png`. If reducing the first kind matters more than overall accuracy, the cutoff on the predicted probability can be raised above 0.5 and the trade-off read off the ROC curve. That is a deployment choice to make openly, not something to hide by changing the reported metrics.

### Q12. Can this certify water as safe to drink? What comes next?

No. pH, TDS and turbidity do not detect E. coli, viruses, pesticides or most other chemicals. The prediction covers the measured physical and chemical parameters against Decree 458/2007 style limits, and the kiosk wording should keep saying that.

Next steps, in order: collect labelled readings from the real Pi at each site and replace the simulated local file (the format is in `data/DATA_DICTIONARY.md`); gather enough local rows to report scores per site; rerun the comparison and see whether the ranking changes; decide on the probability cutoff described in Q11; and keep periodic microbiological testing as a separate check, since no sensor in this project measures it.
