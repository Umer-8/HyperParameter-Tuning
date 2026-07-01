# Hyperparameter Tuning — GridSearchCV vs RandomizedSearchCV

## Files
- `dataset.csv` — 200 labeled samples (positive/negative), same sentiment dataset as Task 7
- `tuning.py` — full pipeline: preprocessing, TF-IDF, baseline Logistic Regression, GridSearchCV,
  RandomizedSearchCV, comparison, plot, saved best model, CLI prediction
- `best_model.pkl` — saved best model (generated after running)
- `tuning_comparison.png` — bar chart of before/after accuracy (generated after running)

## Run
```bash
pip install pandas scikit-learn matplotlib joblib
python tuning.py
```

## What it does
1. Trains a baseline Logistic Regression (TF-IDF + LogisticRegression pipeline, default params)
2. Runs GridSearchCV over `C`, `solver`, `penalty` with 5-fold CV
3. Runs RandomizedSearchCV over the same space with 8 random draws
4. Prints a comparison table (accuracy + training time) for baseline vs both tuning methods
5. Saves the best-performing model with joblib
6. Drops into a CLI where you type text and get a prediction from the tuned model
