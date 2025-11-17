import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from src.data_loader import load_data
from src.preprocess import clean_text
from src.models.evaluate import evaluate_and_save

def train_svm():

    print("="*60)
    print("Training SVM Model")
    print("="*60)

    X_train, X_test, y_train, y_test = load_data()
    X_train = X_train.apply(clean_text)
    X_test = X_test.apply(clean_text)

    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print("Preprocessing complete!")


    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=12000, ngram_range=(1, 3))),
        ('clf', LinearSVC(C=0.5, class_weight='balanced', max_iter=20000))
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)
    print("Training complete!")

    print("Evaluating model...")
    accuracy = evaluate_and_save(pipeline, X_test, y_test, model_name="svm")

    model_filename = 'models/svm_spam_classifier.joblib'
    joblib.dump(pipeline, model_filename)
    print(f"Model saved: {model_filename}")

    print("="*60)
    print(f"TRAINING COMPLETE - Accuracy: {accuracy:.2%}")
    print("="*60)

    return accuracy


if __name__ == "__main__":
    train_svm()