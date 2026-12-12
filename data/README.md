# Data

The raw M5 files are not in this repository. Download them from Kaggle's
[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) competition:

1. Sign in to Kaggle and accept the competition rules on the competition page.
2. Download the data, either from the "Data" tab or with the Kaggle CLI:
   `kaggle competitions download -c m5-forecasting-accuracy`
3. Unzip into `data/raw/`. The pipeline needs:
   - `sales_train_evaluation.csv`: daily unit sales per item and store, d_1 (2011-01-29) to d_1941 (2016-05-22)
   - `calendar.csv`: dates, weekdays, events and SNAP days

   `sell_prices.csv`, `sales_train_validation.csv` and `sample_submission.csv` are not used.

`data/processed/` is created by `src/01_prepare.py` and is not committed either.
