import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import load_data
from preprocess import clean_text

def main():
    print("Loading dataset...")
    X_train, X_test, y_train, y_test = load_data()

    print("Cleaning text (preprocessing)...")
    X_train = X_train.apply(clean_text)
    X_test = X_test.apply(clean_text)

    print("Creating TF-IDF + SVM Pipeline...")
    pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=12000,
        ngram_range=(1, 3)     
    )),
    ('clf', LinearSVC(
        C=0.5,             
        class_weight='balanced',
        max_iter=20000
    ))
])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating model...")
    preds = pipeline.predict(X_test)

    print("Classification Report:")
    print(classification_report(y_test, preds))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))

    joblib.dump(pipeline, 'models/svm_spam_pipeline.joblib')
    print("Model saved in models/svm_spam_pipeline.joblib")

if __name__ == "__main__":
    main()
