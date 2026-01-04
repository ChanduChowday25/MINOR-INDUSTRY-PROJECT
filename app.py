from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd
# Import the new insight generator
from model import ColdFluPredictor, format_predictions, generate_pharma_insights
import os
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Store users in a dictionary (in production, use a database)
users = {}

# Initialize the predictor (only once)
predictor = ColdFluPredictor()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if username in users:
            return render_template('register.html', error='Username already exists')
        
        if password != confirm_password:
            return render_template('register.html', error='Passwords do not match')
        
        users[username] = {
            'email': email,
            'password': generate_password_hash(password)
        }
        
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        if username in users and check_password_hash(users[username]['password'], password):
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for('prediction'))
        else:
            return render_template('login.html', error='Invalid username or password')
    
    return render_template('login.html')

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    report_data = None  # Use a single dictionary for all report data
    
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('prediction.html', error='No file uploaded')
        
        file = request.files['file']
        if file.filename == '':
            return render_template('prediction.html', error='No file selected')
        
        if file and file.filename.endswith('.csv'):
            try:
                df = pd.read_csv(file)
                
                # 1. Train the model (this also calculates metrics)
                predictor.train_model(df)
                
                # 2. Get predictions for next 26 WEEKS (~6 months)
                # This now returns two values
                future_predictions, last_date = predictor.predict_future(df, steps=26)
                
                # 3. Format predictions into weekly data
                # This now requires last_date
                formatted_weeks = format_predictions(future_predictions, last_date)
                
                # 4. Generate the full pharma report
                report_data = generate_pharma_insights(formatted_weeks)
                
                # 5. Add the model performance metrics to the report
                # --- MODIFIED: Removed accuracy_r2 per your request ---
                report_data['metrics'] = {
                    'mse': f"{predictor.mse:.4f}",
                    'rmse': f"{predictor.rmse:.4f}"
                }
                
                # Pass the single 'report' object to the template
                return render_template('prediction.html', report=report_data)
            
            except Exception as e:
                # Catch specific data errors
                if 'Not enough data' in str(e) or 'Validation set is empty' in str(e):
                     return render_template('prediction.html', error=f'Dataset Error: {str(e)} Please use a dataset with more historical data.')
                if "missing a required column: 'iso_week'" in str(e):
                    return render_template('prediction.html', error=f'Dataset Error: {str(e)} Please check your CSV file.')
                return render_template('prediction.html', error=f'Error processing file: {str(e)}')
        else:
            return render_template('prediction.html', error='Please upload a CSV file')
    
    # Render the page initially without any report data
    return render_template('prediction.html', report=report_data)

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    session.pop('username', None)
    flash('You have been logged out.')
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True, port=3000)

