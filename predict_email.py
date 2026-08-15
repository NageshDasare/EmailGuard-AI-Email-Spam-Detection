import joblib
import os


# ============================================================
# FILES
# ============================================================

MODEL_FILE = "spam_model.joblib"
VECTORIZER_FILE = "tfidf_vectorizer.joblib"


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("Loading trained model...")

if not os.path.exists(MODEL_FILE):
    print(f"ERROR: {MODEL_FILE} not found.")
    input("\nPress Enter to exit...")
    raise SystemExit

if not os.path.exists(VECTORIZER_FILE):
    print(f"ERROR: {VECTORIZER_FILE} not found.")
    input("\nPress Enter to exit...")
    raise SystemExit


try:
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)

    print("Model and TF-IDF vectorizer loaded successfully!")

except Exception as e:
    print("\nERROR loading model/vectorizer:")
    print(e)
    input("\nPress Enter to exit...")
    raise SystemExit


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_email(sender, subject, body):

    # Combine the complete email information
    email_text = (
        "sender: " + sender + "\n"
        "subject: " + subject + "\n"
        "body: " + body
    )

    # Convert email to TF-IDF
    email_tfidf = vectorizer.transform([email_text])

    # Prediction
    prediction = model.predict(email_tfidf)[0]

    # Probability
    probabilities = model.predict_proba(email_tfidf)[0]

    confidence = max(probabilities) * 100

    if prediction == 1:
        result = "SPAM"
    else:
        result = "NOT SPAM"

    return result, confidence


# ============================================================
# HEADER
# ============================================================

print("\n")
print("=" * 60)
print("                 EMAILGUARD AI")
print("             EMAIL SPAM DETECTION")
print("=" * 60)

print("\nEnter the complete email details.")
print("Type 'exit' as the sender to close the program.")


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    print("\n" + "-" * 60)

    sender = input("Sender Email: ").strip()

    if sender.lower() == "exit":
        print("\nProgram closed.")
        break

    subject = input("Subject: ").strip()

    print("\nEmail Body:")
    print("(Type your complete email and press Enter)")

    body = input("> ").strip()

    # ========================================================
    # VALIDATION
    # ========================================================

    if sender == "" and subject == "" and body == "":
        print("\nERROR: Please enter email details.")
        continue

    if subject == "" and body == "":
        print("\nERROR: Please enter at least a subject or email body.")
        continue

    # ========================================================
    # PREDICT
    # ========================================================

    result, confidence = predict_email(
        sender,
        subject,
        body
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    print("\n")
    print("=" * 60)
    print("                    PREDICTION")
    print("=" * 60)

    print(f"\nResult     : {result}")
    print(f"Confidence : {confidence:.2f}%")

    if result == "SPAM":

        print("\nWarning: This email is classified as SPAM.")

    else:

        print("\nThis email is classified as NOT SPAM.")

    print("=" * 60)