# Gaming Addiction & Academic Performance Analysis

**COM4303 · Data Science · Individual Mini Project**

> **Data disclosure:** All 750 original records in this repository are synthetic. They do not represent actual student survey responses. Gaming duration is an exposure variable, not a diagnosis of addiction. Results demonstrate a data science workflow and must not be interpreted as empirical or causal findings.

## Research question

How are daily gaming, study and sleep hours associated with academic scores, and how much does adding study and sleep improve prediction over gaming hours alone?

The original contribution is a controlled comparison of a gaming-only model and an all-habits model on the same held-out observations. Regression predicts a continuous academic score; classification predicts whether a score reaches a project-defined 50% threshold.

## Results (synthetic demonstration)

756 raw rows → 745 clean rows → 596 training and 149 test observations.

| Regression model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean baseline | 10.407 | 13.619 | ~0.000 |
| Gaming-only linear | 8.944 | 11.411 | 0.298 |
| All-habits linear | **7.530** | **9.263** | **0.537** |
| Random forest | 7.795 | 9.519 | 0.511 |

Adding study and sleep reduced test RMSE by 18.8%. Logistic regression achieved 81.9% accuracy (70.5% majority-class baseline), 74.6% balanced accuracy and 0.764 macro-F1. These metrics reflect the simulated relationships, not real-world predictive validity.

![Held-out regression evaluation](visualizations/04_regression_evaluation.png)

## Repository structure

```text
Gaming-Academic-Performance-Analysis/
├── Gaming_Analysis.ipynb         # Standalone Colab/Jupyter notebook
├── main.py                      # Complete runnable Python script
├── student_gaming_data.csv      # Synthetic raw dataset
├── requirements.txt
├── survey_template.csv          # Empty template for future genuine data
├── DATA_DICTIONARY.md
├── report.pdf                   # Five-page assignment report
├── visualizations/              # Generated figures
└── results/                     # Cleaning audit, metrics and predictions
```

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook** and upload `Gaming_Analysis.ipynb`.
3. Optional: upload `student_gaming_data.csv` in the Files sidebar. If absent, the notebook regenerates the same synthetic dataset with seed 42.
4. Choose **Runtime → Run all**. The notebook saves figures and metrics in `visualizations/` and `results/`.
5. Save a copy to Drive, and use **Share** to copy the notebook link. Select the access setting required by your lecturer.

## Run locally

Requires Python 3.10+.

```bash
python -m pip install -r requirements.txt
python main.py
```

Alternatively open the notebook in Jupyter. Run from the repository folder.

## Upload to GitHub

1. Extract the project ZIP.
2. On [GitHub](https://github.com/new), create a repository named `gaming-academic-performance-analysis`.
3. Choose visibility appropriate to your assignment. If it is private, grant the lecturer access.
4. Use **Add file → Upload files** and drag the **contents** of the extracted project folder (including the `results` and `visualizations` directories), not the ZIP. Commit.
5. Copy the repository URL and enter it (or the Colab link) in the report's first-page URL field. If desired, open the GitHub-hosted notebook through Colab's **File → Open notebook → GitHub** tab.

## Method and data quality

- Remove duplicate student identifiers; coerce numeric fields; mark impossible values as missing; reject impossible complete daily time totals.
- Exclude missing targets rather than inventing scores.
- Keep missing predictors; use train-only median imputation in every model pipeline.
- Use an 80/20 split (seed 42), stratified by the derived score threshold for a common test set.
- Evaluate regression with MAE, RMSE and R² and classification with accuracy, balanced accuracy and macro-F1.
- The notebook separates exploratory findings from predictive evaluation.

## Replace with real survey data

Use `survey_template.csv` and the data dictionary to collect anonymous, voluntary observations with any necessary institutional permission. Do not collect names or other direct identifiers. Replace the raw CSV, update the data-source label in the notebook/script, rerun every analysis, and rewrite the report to reflect the new data and metrics. The precomputed report is only valid for the included synthetic file.

**Context source:** Hossain et al., *Scientific Data*, 12, 1943 (2025), [doi:10.1038/s41597-025-05614-4](https://doi.org/10.1038/s41597-025-05614-4). The study provides background on student gaming behavior; its records were not used for this project.

**Submission reminder:** Fill in your own name, student ID and actual repository/notebook URL in the report. Review the methods and discuss the limitations in your own words.
