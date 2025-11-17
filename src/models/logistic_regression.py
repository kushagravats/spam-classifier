import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.data_loader import load_data
from src.preprocess import clean_text
from src.models.evaluate import evaluate_and_save

def train_logistic_regression():

    X_train, X_test, y_train, y_test = load_data()
    X_train = X_train.apply(clean_text)
    X_test = X_test.apply(clean_text)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=12000, ngram_range=(1, 3))),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])

    print("Training Logistic Regression model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating Logistic Regression model...")
    accuracy = evaluate_and_save(pipeline, X_test, y_test, model_name="logistic_regression")

    joblib.dump(pipeline, 'models/logistic_regression_spam_classifier.joblib')

    return accuracy

if __name__ == "__main__":
    train_logistic_regression()