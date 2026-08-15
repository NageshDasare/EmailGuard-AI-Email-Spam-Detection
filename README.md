# EmailGuard AI - Email Spam Detection

An NLP-based Machine Learning project that classifies email messages as **SPAM** or **NOT SPAM** using **TF-IDF** feature extraction and a **Multinomial Naive Bayes** classifier.

This project was developed as part of an **AI & Data Science Internship** to demonstrate practical skills in data preprocessing, Natural Language Processing, machine learning model development, evaluation, and prediction.

---

## Project Overview

Email spam is a common problem where unwanted or suspicious messages reach users' inboxes.

This project uses Natural Language Processing and Machine Learning to analyze email text and classify it into:

- **SPAM** - unwanted or suspicious email
- **NOT SPAM** - legitimate email

The trained model is saved and can be loaded later to predict new email messages without retraining the model.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Joblib
- Jupyter Notebook

---

## Machine Learning Workflow

```text
Email Dataset
      |
      v
Data Loading
      |
      v
Data Cleaning & Preprocessing
      |
      v
Train-Test Split
      |
      v
TF-IDF Feature Extraction
      |
      v
Multinomial Naive Bayes
      |
      v
Model Evaluation
      |
      v
Save Trained Model
      |
      v
Email Prediction

Dataset

Dataset: SpamAssassin Email Dataset

The original dataset contains 16,698 email records with multiple columns.

During preprocessing, the relevant email text and label columns were selected and unusable records were removed.

Cleaned Dataset
Total cleaned samples: 2,795
Spam emails: 1,660
Legitimate emails: 1,135
Columns Used
body - Email message text
label - Email classification label
Data Preprocessing

The following preprocessing steps were performed:

Loaded the dataset using Pandas
Selected the required text and label columns
Removed missing and unusable records
Prepared the email text for NLP processing
Prepared the target labels
Split the dataset into training and testing sets
Dataset Split
Training samples: 2,236
Testing samples: 559
TF-IDF Feature Extraction

TF-IDF (Term Frequency-Inverse Document Frequency) was used to convert email text into numerical features.

The project generated 5,000 TF-IDF features.

Feature Shapes

Training data:

(2236, 5000)

Testing data:

(559, 5000)
Machine Learning Model
Multinomial Naive Bayes

A Multinomial Naive Bayes classifier was trained using the TF-IDF features.

Multinomial Naive Bayes is well suited for text classification tasks because it works effectively with high-dimensional text features.

The trained model was saved using Joblib for later prediction.

Model Performance

The model was evaluated using the held-out test dataset.

Metric	Score
Accuracy	96.42%
Precision	96.15%
Recall	97.89%
F1 Score	97.01%
Email Prediction

The project includes a standalone prediction script:

predict_email.py

The script loads the saved:

Multinomial Naive Bayes model
TF-IDF vectorizer

The user can enter:

Sender email
Email subject
Email body

The entered email text is transformed using the saved TF-IDF vectorizer and classified using the trained model.

Example Input
Sender Email: example@gmail.com

Subject: Congratulations! You won a prize

Email Body:
Click here to claim your reward.
Example Output
============================================================
                    PREDICTION
============================================================

Result     : SPAM
Confidence : 74.27%

Warning: This email is classified as SPAM.
Project Structure
Task4_Email_Spam_Detection/
|
|-- Email_Spam_Detection.ipynb
|-- train_model.py
|-- predict_email.py
|-- SpamAssasin.csv
|-- spam_model.joblib
|-- tfidf_vectorizer.joblib
|-- README.md
|-- requirements.txt
File Description
File	Description
Email_Spam_Detection.ipynb	Jupyter Notebook containing the project workflow
train_model.py	Script for preprocessing, training, evaluation, and saving the model
predict_email.py	Script for predicting new email messages
SpamAssasin.csv	Email dataset
spam_model.joblib	Trained Multinomial Naive Bayes model
tfidf_vectorizer.joblib	Saved TF-IDF vectorizer
README.md	Project documentation
requirements.txt	Python dependencies
How to Run
1. Create a Virtual Environment
python -m venv .venv
2. Activate the Virtual Environment

For Windows:

.venv\Scripts\activate
3. Install Dependencies
pip install -r requirements.txt
4. Train the Model

To train the model again using the dataset:

python train_model.py

This creates:

spam_model.joblib
tfidf_vectorizer.joblib
5. Run Email Prediction
python predict_email.py

Enter the sender email, subject, and email body when prompted.

Key Learning Outcomes

This project provided practical experience in:

Data preprocessing
Data cleaning
Natural Language Processing
Text classification
TF-IDF feature extraction
Machine Learning model training
Multinomial Naive Bayes
Train-test splitting
Model evaluation
Accuracy, Precision, Recall, and F1 Score
Model serialization using Joblib
Building a standalone prediction system
Future Improvements

Possible future improvements include:

Developing a web-based interface
Comparing multiple machine learning algorithms
Improving text preprocessing
Adding phishing-specific detection features
Adding more email-related features
Deploying the model as a web application
Author

Nagesh Dasare

B.E. Artificial Intelligence & Machine Learning
Sri Sairam College of Engineering, Bengaluru

Skills: Python | Machine Learning | NLP | Data Science | Generative AI
```
