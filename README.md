# Human Activity Recognition Project

Students: Luis Garcia and Sahib Kullar

This project compares a random forest using UCI's 561 engineered features with temporal 1D CNNs trained on six-channel sensor windows.

## Checkpoint 1

Open `notebooks/01_data_preparation_and_temporal_cnn_setup.ipynb` and run all cells. The notebook:

- downloads the official UCI HAR archive if it is missing;
- loads body acceleration and body gyroscope windows;
- audits shapes, labels, subjects, and finite values;
- creates a subject-wise training/validation split while preserving UCI's test subjects;
- standardizes sensor channels using training subjects only;
- saves cleaned CNN windows and random-forest features;
- creates class-balance and sample-window figures; and
- verifies the `(batch, channels, time)` input expected by PyTorch `Conv1d`.

The dataset is time-series data that UCI has already segmented into 2.56-second windows with 128 readings and 50% overlap. The CNN will train on mini-batches of complete windows, not on individual sensor readings.

## Main generated files

- `data/processed/uci_har_subjectwise_cleaned.npz`
- `data/processed/split_summary.csv`
- `data/processed/cleaning_report.json`
- `figures/checkpoint1_class_balance.png`
- `figures/checkpoint1_sample_windows.png`

Dataset source: UCI Machine Learning Repository, Human Activity Recognition Using Smartphones, DOI `10.24432/C54S4K`.
