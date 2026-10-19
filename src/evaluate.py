import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay


# accuracy and macro F1 for each split
def score_splits(model, splits):
    rows = []
    for name, X, y in splits:
        pred = model.predict(X)
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro")
        rows.append([name, round(acc, 3), round(f1, 3)])
    return pd.DataFrame(rows, columns=["split", "accuracy", "macro_f1"])


def plot_confusion_matrix(model, X, y, class_names, title, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_estimator(
        model,
        X,
        y,
        display_labels=class_names,
        xticks_rotation=45,
        ax=ax,
        colorbar=False,
    )
    ax.set_title(title)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    plt.show()
