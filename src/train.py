from src.models.naive_bayes import train_naive_bayes
from src.models.logistic_regression import train_logistic_regression
from src.models.svm import train_svm

def compare_models():
    results = {}

    models = {
        'naive_bayes': train_naive_bayes,
        'logistic_regression': train_logistic_regression,
        'svm': train_svm
    }

    for model_name, train_func in models.items():
        print(f"\n\nTraining {model_name}...")

        try:
            accuracy = train_func()
            if accuracy is None:
                print(f"Warning: {model_name} returned None for accuracy, setting to 0.0")
                accuracy = 0.0

        except Exception as e:
            
            print(f"Error encountered while training {model_name}: {e}")
            accuracy = 0.0
        results[model_name] = accuracy

    print("\n" + "="*60)
    print("FINAL COMPARISON")
    
    for model_name, acc in sorted(results.items(), key=lambda item: item[1], reverse=True):
        print(f"{model_name:20s}: {acc:.2%}")

    best_model = max(results, key=results.get)
    print(f"\nBest Model: {best_model} ({results[best_model]:.2%})")


if __name__ == "__main__":
    compare_models()
