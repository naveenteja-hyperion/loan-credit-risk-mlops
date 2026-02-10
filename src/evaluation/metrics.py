from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def classification_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label="Y"),
        "recall": recall_score(y_true, y_pred, pos_label="Y"),
        "f1_score": f1_score(y_true, y_pred, pos_label="Y"),
    }
