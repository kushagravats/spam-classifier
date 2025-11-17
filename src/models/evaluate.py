from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import json
from datetime import datetime

def evaluate_and_save(model, X_test, y_test, model_name="model"):

    """Evaluate model and save results to file"""
    
    predictions = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    
    print(f"\n{'='*50}")
    print(f"Results for {model_name}")
    print(f"{'='*50}")
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(report)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    with open('results.txt', 'a') as f:
        f.write(f"\n{'='*60}\n")
        f.write(f"Experiment: {model_name}\n")
        f.write(f"Date: {timestamp}\n")
        f.write(f"{'='*60}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write(f"\nConfusion Matrix:\n{cm}\n")
        f.write(f"{'='*60}\n\n")
    
    print(f"\nResults saved to results.txt")
    
    return accuracy
