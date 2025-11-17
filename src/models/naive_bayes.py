import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from src.data_loader import load_data
from src.preprocess import clean_text
from src.models.evaluate import evaluate_and_save

def train_naive_bayes():

    X_train, X_test, y_train, y_test = load_data()
    X_train = X_train.apply(clean_text)
    X_test = X_test.apply(clean_text)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features = 10000, ngram_range = (1, 2))),
        ('clf', MultinomialNB())
    ])

    print("Training Naive Bayes model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating Naive Byaes model...")
    accuracy = evaluate_and_save(pipeline, X_test, y_test, model_name="naive_bayes")

    joblib.dump(pipeline, 'models/naive_bayes_spam_classifier.joblib')

    return accuracy

if __name__ == "__main__":
    train_naive_bayes()