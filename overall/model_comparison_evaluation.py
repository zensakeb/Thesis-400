import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
from fpdf import FPDF
import tempfile
import os

# Load dataset
df = pd.read_csv(
    'SMSSpamCollection.csv',
    sep='\t',
    header=None,
    names=['label', 'text'],
    on_bad_lines='skip',
    engine='python'
)

# Load preprocessing components (tokenizer, label encoder, max_length)
with open('preprocessing_components.pkl', 'rb') as f:
    components = pickle.load(f)

tokenizer = components['tokenizer']
label_encoder = components['label_encoder']
max_length = components['max_length']

def preprocess_for_dnn(texts):
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=max_length, padding='post')

X = preprocess_for_dnn(df['text'].tolist())
y = label_encoder.transform(df['label'].tolist())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Load federated deep learning model
federated_model = tf.keras.models.load_model('universal_federated_model.h5')

# Predict with federated model
y_pred = (federated_model.predict(X_test) > 0.5).astype(int).flatten()

class PDFReport(FPDF):
    def chapter_title(self, title):
        self.set_font('Arial', 'B', 16)
        self.cell(0, 10, title, 0, 1, 'C')
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 12)
        for line in body.split('\n'):
            self.multi_cell(0, 8, line)
        self.ln()

    def add_confusion_matrix(self, y_true, y_pred, labels, title):
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(cmap=plt.cm.Blues)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmpfile:
            plt.title(title)
            plt.savefig(tmpfile.name)
            plt.close()
            epw = self.w - 2 * self.l_margin
            self.image(tmpfile.name, w=epw)
        self.ln()
        os.unlink(tmpfile.name)

def create_report(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred)
    title = f"{name} (Accuracy: {acc:.4f})"
    return title, report, acc

# Start PDF report
pdf = PDFReport()
pdf.add_page()
pdf.chapter_title("Federated and Classical Models Evaluation Report")

# Federated model report
title, report, acc_fed = create_report("Federated Deep Neural Network Model", y_test, y_pred)
pdf.chapter_title(title)
pdf.chapter_body(report)
pdf.add_confusion_matrix(y_test, y_pred, label_encoder.classes_, "Federated Model Confusion Matrix")

# Prepare classical ML data (simple Bag of Words)
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer()
X_bow = vectorizer.fit_transform(df['text'].tolist())
X_train_bow, X_test_bow, _, _ = train_test_split(X_bow, y, test_size=0.3, random_state=42)

models = {
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "Naive Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "AdaBoost": AdaBoostClassifier()
}

accuracies = {'Federated Model': acc_fed}

for name, model in models.items():
    if name == "Naive Bayes":
        model.fit(X_train_bow.toarray(), y_train)
        y_pred_clf = model.predict(X_test_bow.toarray())
    else:
        model.fit(X_train_bow, y_train)
        y_pred_clf = model.predict(X_test_bow)

    title, report, acc = create_report(name, y_test, y_pred_clf)
    accuracies[name] = acc

    pdf.chapter_title(title)
    pdf.chapter_body(report)
    pdf.add_confusion_matrix(y_test, y_pred_clf, label_encoder.classes_, f"{name} Confusion Matrix")

# Plot accuracy comparison bar chart in memory and add to PDF
plt.figure(figsize=(10,6))
plt.barh(list(accuracies.keys()), list(accuracies.values()), color='skyblue')
plt.xlabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.xlim(0, 1)

with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmpfile:
    plt.savefig(tmpfile.name, format='png')
    plt.close()
    pdf.add_page()
    pdf.chapter_title("Model Accuracy Comparison")
    epw = pdf.w - 2 * pdf.l_margin
    pdf.image(tmpfile.name, w=epw)
os.unlink(tmpfile.name)

pdf.output("model_evaluation_report.pdf")

print("Unified evaluation PDF report generated as model_evaluation_report.pdf")
