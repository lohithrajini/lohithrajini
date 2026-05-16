from flask import Flask, render_template, request, redirect, url_for, session, flash, get_flashed_messages
import MySQLdb.cursors
import re
import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from flask_mysqldb import MySQL

# ------------------ FLASK SETUP ------------------
app = Flask(__name__)
app.secret_key = 'your_secret_key'

# ------------------ DATABASE SETUP ------------------
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = ''
app.config['MYSQL_DB'] = 'plant_users'

mysql = MySQL(app)

# ------------------ LOAD CNN MODEL ------------------
try:
    model = tf.keras.models.load_model('model/plant_model.keras')
except:
    model = tf.keras.models.load_model('model/plant_model.h5')
CLASS_NAMES = sorted(os.listdir('dataset'))
print("Loaded Classes:", CLASS_NAMES)

# ------------------ HOME PAGE ------------------
@app.route('/')
def home():
    loggedin = 'loggedin' in session
    return render_template('plant_disease_detection.html', name=session.get('name'), loggedin=loggedin)

@app.route('/home')
def home_redirect():
    return redirect(url_for('home'))

# ------------------ LOGIN PAGE ------------------
@app.route('/login')
def login_page():
    get_flashed_messages()  # Clear old messages on refresh
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login_user():
    email = request.form['email']
    password = request.form['password']

    cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    cursor.execute('SELECT * FROM users WHERE email = %s AND password = %s', (email, password))
    user = cursor.fetchone()

    if user:
        session['loggedin'] = True
        session['name'] = user['name']
        session['email'] = user['email']
        return redirect(url_for('home'))
    else:
        flash('Incorrect email or password!', 'error')
        return redirect(url_for('login_page'))

# ------------------ REGISTER PAGE ------------------
@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/register', methods=['POST'])
def register_user():
    name = request.form['name']
    email = request.form['email']
    password = request.form['password']

    cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    cursor.execute('SELECT * FROM users WHERE email = %s', [email])
    account = cursor.fetchone()

    if account:
        flash('Email already exists!', 'danger')
    elif not re.match(r'[^@]+@[^@]+\.[^@]+', email):
        flash('Invalid email address!', 'danger')
    elif not name or not password or not email:
        flash('Please fill out the form!', 'danger')
    else:
        cursor.execute('INSERT INTO users (name, email, password) VALUES (%s, %s, %s)', (name, email, password))
        mysql.connection.commit()
        flash('Registration successful! You can now log in.', 'success')
    return redirect(url_for('login_page'))

# ------------------ LOGOUT ------------------
@app.route('/logout')
def logout():
    session.pop('loggedin', None)
    session.pop('name', None)
    session.pop('email', None)
    return redirect(url_for('home'))

# ------------------ PREDICTION FUNCTION ------------------
@app.route('/predict', methods=['POST'])
def predict():
    if 'loggedin' not in session:
        return redirect(url_for('login_page'))

    if 'file' not in request.files:
        flash('No file uploaded!', 'error')
        return redirect(url_for('home'))

    file = request.files['file']
    if file.filename == '':
        flash('No file selected!', 'error')
        return redirect(url_for('home'))

    filepath = os.path.join('static', file.filename)
    file.save(filepath)

    # Preprocess image
    img = image.load_img(filepath, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict disease
    predictions = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = round(float(np.max(predictions)) * 100, 2)

    # Extract plant and disease names
    parts = predicted_class.replace('__', '_').split('_')
    plant_name = parts[0].capitalize() if parts else "Unknown"
    disease_name = " ".join(parts[1:]).replace('___', '').replace('_', ' ').strip().capitalize()

    return render_template(
        'plant_disease_detection.html',
        plant=plant_name,
        disease=disease_name,
        confidence=confidence,
        img_path=filepath,
        name=session['name'],
        loggedin=True
    )

# ------------------ RUN APP ------------------
if __name__ == '__main__':
    app.run(debug=True)
