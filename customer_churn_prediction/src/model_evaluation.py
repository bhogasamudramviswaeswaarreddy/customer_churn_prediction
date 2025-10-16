from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import json

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    metrics = {
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }

    with open('artifacts/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    return metrics
