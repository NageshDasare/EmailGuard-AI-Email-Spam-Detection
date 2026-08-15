import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ============================================================
# 1. LOAD DATASET
# ============================================================

DATASET_FILE = "SpamAssasin.csv"

print("\nLoading dataset...")

df = pd.read_csv(DATASET_FILE)

print("Dataset loaded successfully.")
print("Shape:", df.shape)
print("Columns:", list(df.columns))


# ============================================================
# 2. FIND TEXT AND LABEL COLUMNS
# ============================================================

text_column = None
label_column = None

possible_text_columns = [
    "text",
    "body",
    "message",
    "email",
    "content",
    "mail"
]

possible_label_columns = [
    "label",
    "class",
    "category",
    "target",
    "spam"
]

for col in possible_text_columns:
    if col in df.columns:
        text_column = col
        break

for col in possible_label_columns:
    if col in df.columns:
        label_column = col
        break


# If automatic detection fails, use first two columns
if text_column is None or label_column is None:

    print("\nAutomatic column detection failed.")

    print("Available columns:")
    for i, col in enumerate(df.columns):
        print(i, ":", col)

    # Common SpamAssassin structure
    text_column = df.columns[0]
    label_column = df.columns[1]

    print("\nUsing:")
    print("Text column :", text_column)
    print("Label column:", label_column)


print("\nText column :", text_column)
print("Label column:", label_column)


# ============================================================
# 3. CLEAN DATA
# ============================================================

df = df[[text_column, label_column]].copy()

df[text_column] = df[text_column].fillna("").astype(str)
df[label_column] = df[label_column].fillna("").astype(str).str.lower().str.strip()

# Remove empty emails
df = df[df[text_column].str.strip() != ""]

# Convert labels
def convert_label(value):

    value = str(value).lower().strip()

    if value in ["spam", "1", "true", "junk"]:
        return 1

    if value in ["ham", "0", "false", "legitimate", "normal"]:
        return 0

    return None


df["target"] = df[label_column].apply(convert_label)

# Remove unknown labels
df = df.dropna(subset=["target"])

df["target"] = df["target"].astype(int)


print("\nClean dataset shape:", df.shape)

print("\nLabel distribution:")
print(df["target"].value_counts())


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

X = df[text_column]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# 5. TF-IDF
# ============================================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    lowercase=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape :", X_test_tfidf.shape)


# ============================================================
# 6. TRAIN NAIVE BAYES MODEL
# ============================================================

print("\nTraining Naive Bayes model...")

model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

print("Model training completed.")


# ============================================================
# 7. EVALUATION
# ============================================================

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)


print("\n========================================")
print("MODEL PERFORMANCE")
print("========================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

print("========================================")


# ============================================================
# 8. SAVE MODEL
# ============================================================

print("\nSaving model...")

joblib.dump(model, "spam_model.joblib")
joblib.dump(vectorizer, "tfidf_vectorizer.joblib")

print("\nSUCCESS!")
print("Created:")
print("  spam_model.joblib")
print("  tfidf_vectorizer.joblib")


# ============================================================
# 9. VERIFY SAVED FILES
# ============================================================

print("\nVerifying saved files...")

test_model = joblib.load("spam_model.joblib")
test_vectorizer = joblib.load("tfidf_vectorizer.joblib")

print("Model type      :", type(test_model))
print("Vectorizer type :", type(test_vectorizer))

print("\nModel and vectorizer loaded successfully.")

print("\nTraining completed successfully!")