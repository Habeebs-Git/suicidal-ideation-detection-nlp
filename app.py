from flask import Flask, request, render_template, redirect, session, url_for, flash
import numpy as np
import pandas as pd
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load tokenizer
with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

# Load trained LSTM model
model = load_model("suicides.h5")
maxlen = 28  # ✅ MUST match what was used during training

# Flask setup
app = Flask(__name__)
app.secret_key = 'abcd123'
users = {}

# Text preprocessing
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return redirect(url_for('signup'))
        if username not in users:
            users[username] = {'password': password}
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        else:
            flash('User already exists', 'error')
            return redirect(url_for('signup'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and users[username]['password'] == password:
            session['username'] = username
            flash('Successfully logged in', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password', 'error')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/index')
def index():
    if 'username' in session:
        return render_template('index.html')
    else:
        flash('You need to log in first', 'error')
        return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        tweet_text = request.form.get("reviewText", "").strip()
        if not tweet_text:
            flash("Tweet text is required!", "error")
            return redirect(url_for("index"))

        # Preprocess input
        cleaned_text = preprocess_text(tweet_text)
        df_text = pd.DataFrame(index=[0], data=cleaned_text, columns=['data'])
        sequences = tokenizer.texts_to_sequences(df_text['data'].astype('U'))
        padded = pad_sequences(sequences, maxlen=maxlen)

        # Make prediction
        prediction = model.predict(padded, batch_size=1, verbose=0)
        predicted_class = np.argmax(prediction)

        # Class label mapping
        class_mapping = {
            0: "Non_Suicidal_Note",
            1: "Suicidal_Note",
        }

        predicted_label = class_mapping.get(predicted_class, "Unknown")

        return render_template("result.html", tweet=tweet_text, result=predicted_label)

    except Exception as e:
        print("Prediction Error:", str(e))
        flash("An error occurred during prediction.", "error")
        return redirect(url_for("index"))
@app.route('/performance')
def performance():
    df = pd.read_csv('suicidal_ideation_reddit_annotated.csv')
    wait_counts = Counter(df['label'])  # Use the exact column name from your CSV
    labels = list(wait_counts.keys())
    values = list(wait_counts.values())
    return render_template('performance.html', labels=labels, values=values)
if __name__ == '__main__':
    app.run(debug=True)
