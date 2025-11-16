import joblib
from preprocess import clean_text

def load_pipeline(path = 'models/svm_spam_pipeline.joblib'):
    return joblib.load(path)

def predict_email(text, pipeline):
    
    cleaned = clean_text(text)
    label = pipeline.predict([cleaned])[0]
    return "SPAM" if label == 1 else "HAM"

if __name__ == "__main__":
    
    pipeline = load_pipeline()
    print("\n--- Email Spam Classifier ---\n")
    email = input("Enter email or SMS text:\n")
    print("Prediction:", predict_email(email, pipeline))