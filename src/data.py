import numpy as np

DATA_PATH = "../data/processed/uci_har_subjectwise_cleaned.npz"


# loads the 561 UCI features and labels for each split
def load_features(path=DATA_PATH):
    data = np.load(path)
    X_train = data["features_train"]
    y_train = data["y_train"]
    X_val = data["features_val"]
    y_val = data["y_val"]
    X_test = data["features_test"]
    y_test = data["y_test"]
    activity_names = data["activity_names"]
    return X_train, y_train, X_val, y_val, X_test, y_test, activity_names
