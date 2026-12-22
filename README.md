# BookSight

BookSight is a Streamlit app for reviewing hotel booking cancellation risk. It uses the project's saved preprocessing pipeline and Random Forest model. Model scores are not calibrated probabilities.

## Run locally

Use Python 3.13 and install the pinned packages:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Build the saved prediction pipeline and page assets from the project files:

```powershell
..venv\Scripts\python.exe scripts\build_pipeline.py
..venv\Scripts\python.exe scripts\build_assets.py
..venv\Scripts\python.exe scripts\time_shift_check.py
```

Start the app from the project root:

```powershell
..venv\Scripts\streamlit.exe run streamlit_app.py
```

Run the AppTest smoke checks:

```powershell
..venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Project structure

```text
streamlit_app.py              Streamlit entry point and navigation
app_pages/                    Dashboard, prediction, models, insights, and team pages
src/                          Shared settings, model loading, features, and explanations
scripts/                      Pipeline, chart assets, and time-shift builders
assets/                       CSS and precomputed data used by the pages
models/                       Saved models and the compressed BookSight pipeline
data/                         Raw, cleaned, and processed project data
notebook/                     Project analysis and modelling notebooks
tests/                        AppTest smoke checks
```

## Data and model

The data is the Hotel Booking Demand dataset from Kaggle. The cleaned project file has 119,210 rows and 28 columns. The prediction target is `is_canceled`. `reservation_status` and `reservation_status_date` are removed because they describe the outcome.

The team model was saved with scikit-learn 1.8.0. `scripts/build_pipeline.py` combines the saved preprocessor and Random Forest without refitting, then checks its predictions against the recorded test metrics. The compressed `models/booksight_pipeline.joblib` is the model file needed at app runtime. The two original 198 MB Random Forest files are ignored by `.gitignore` and are not needed after the combined pipeline is built.

`scripts/build_assets.py` saves test-set scores, risk levels, the confusion matrix, ROC points, error summaries, and SHAP data. Global SHAP summaries use approximate TreeSHAP on a reproducible 1,000-row sample. The per-booking explanation on the Predict page uses TreeExplainer for that booking.

`scripts/time_shift_check.py` is an extra check. It drops `arrival_date_year`, fits preprocessing separately on each training split, and compares the same smaller Random Forest on a random split and a 2015–2016 to 2017 split. It does not replace the team's saved model or test results.

## Deploy to Streamlit Community Cloud

1. Build and include `models/booksight_pipeline.joblib` and the generated files in `assets/`.
2. Include `requirements.txt` and set `streamlit_app.py` as the app entry point.
3. Keep `models/best_model.pkl` and `models/random_forest.pkl` out of the deployment repository; both are ignored because each is about 198 MB.
4. Confirm that all included files are below 100 MB and run the smoke checks before deployment.

The dataset license still needs confirmation. The team page uses placeholder names and initials until team names and photos are supplied.
