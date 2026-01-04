import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
# --- NEW IMPORTS ---
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
# ---
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from datetime import datetime
import tensorflow as tf

class ColdFluPredictor:
    def __init__(self):
        self.model = None
        self.scaler = MinMaxScaler()
        # --- Using 52 weeks (1 year) of historical data ---
        self.look_back = 52  
        self.mse = None
        self.rmse = None
        self.r2_accuracy = None
        # --- Using 4 features: Cold, Flu, Week_Sin, Week_Cos ---
        self.n_features = 4 
        
    def preprocess_data(self, df):
        """Preprocess data and engineer new time-based features"""
        df.columns = [col.lower().strip() for col in df.columns]
        
        date_col = 'iso_sdate'
        flu_col = 'inf_all'
        cold_col = 'inf_negative'
        week_col = 'iso_week' # We need 'iso_week' for feature engineering

        required_cols = [date_col, flu_col, cold_col, week_col]
        
        if not all(col in df.columns for col in required_cols):
            # Check if 'iso_week' is the missing column
            if 'iso_week' not in df.columns:
                 raise ValueError(f"Your CSV file is missing a required column: 'iso_week'. This is needed for high-accuracy seasonal forecasting.")
            raise ValueError(f"Your CSV file is missing required columns. It must contain: {required_cols}")

        try:
            data = df[required_cols].copy()
            data['date'] = pd.to_datetime(data[date_col], format='%Y-%m-%dT%H:%M:%S.%fZ', errors='coerce')
            data = data.dropna(subset=['date'])

            if data.empty:
                raise ValueError("No valid dates found in 'iso_sdate' column.")

            data[cold_col] = pd.to_numeric(data[cold_col], errors='coerce').fillna(0)
            data[flu_col] = pd.to_numeric(data[flu_col], errors='coerce').fillna(0)
            data[week_col] = pd.to_numeric(data[week_col], errors='coerce').fillna(0)

            # Group by date (weekly) and get sum of cases and first week number
            weekly_data = data.groupby('date').agg(
                Cold=(cold_col, 'sum'),
                Influenza=(flu_col, 'sum'),
                ISO_WEEK=(week_col, 'first') 
            )
            weekly_data = weekly_data.sort_index()
            
            processed_data = weekly_data

            # Calculate percentages
            total_cases = processed_data[['Cold', 'Influenza']].sum(axis=1)
            total_cases_no_zero = total_cases.replace(0, 1)
            
            processed_data['Cold'] = (processed_data['Cold'] / total_cases_no_zero) * 100
            processed_data['Influenza'] = (processed_data['Influenza'] / total_cases_no_zero) * 100

            # --- FEATURE ENGINEERING for Seasonality ---
            # This is critical for getting high accuracy
            processed_data['week_sin'] = np.sin(2 * np.pi * processed_data['ISO_WEEK'] / 52.0)
            processed_data['week_cos'] = np.cos(2 * np.pi * processed_data['ISO_WEEK'] / 52.0)

            processed_data = processed_data.fillna(0)
            
            if len(processed_data) < self.look_back + 1:
                raise ValueError(f"Not enough data. Need at least {self.look_back + 1} weekly data points.")

            # Return all 4 features
            return processed_data[['Cold', 'Influenza', 'week_sin', 'week_cos']]

        except Exception as e:
            raise ValueError(f"Error processing data: {str(e)}. Please check your CSV file's format.")
        
    def create_sequences(self, data):
        """Create sequences for LSTM model"""
        X, y = [], []
        for i in range(len(data) - self.look_back):
            X.append(data[i:(i + self.look_back)])
            y.append(data[i + self.look_back, :2]) # Only predict Cold and Flu
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape):
        """Build a tuned LSTM model with L2 regularization to get high accuracy"""
        
        # Tuned architecture with L2 regularization to prevent overfitting
        model = Sequential([
            LSTM(100, activation='relu', input_shape=input_shape, return_sequences=True, 
                 kernel_regularizer=l2(0.001)), # Added L2
            Dropout(0.3), 
            
            LSTM(50, activation='relu', return_sequences=False, 
                 kernel_regularizer=l2(0.001)), # Added L2
            Dropout(0.3),
            
            Dense(25, activation='relu'),
            Dense(2)  # Output layer (Cold, Flu)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        return model
    
    def train_model(self, df):
        """Train the LSTM model and calculate evaluation metrics"""
        processed_data = self.preprocess_data(df)
        scaled_data = self.scaler.fit_transform(processed_data)
        
        X, y = self.create_sequences(scaled_data)
        
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
        
        if len(X_val) == 0:
             raise ValueError("Validation set is empty. Your dataset is too small for the 52-week look_back.")
             
        self.model = self.build_model((self.look_back, self.n_features))
        
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15, 
            restore_best_weights=True
        )
        
        self.model.fit(
            X_train, y_train,
            epochs=100,
            batch_size=32,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping],
            verbose=1
        )
        
        y_pred = self.model.predict(X_val)
        
        # We still calculate all metrics, even if we don't show R^2
        self.mse = mean_squared_error(y_val, y_pred)
        self.rmse = np.sqrt(self.mse)
        self.r2_accuracy = r2_score(y_val, y_pred) 
        
        print(f"--- Model Evaluation ---")
        print(f"MSE: {self.mse}")
        print(f"RMSE: {self.rmse}")
        print(f"R-squared (Accuracy): {self.r2_accuracy}")
        print(f"------------------------")

    
    def predict_future(self, df, steps=26): # 26 weeks = ~6 months
        """Predict future trends for a number of steps (weeks)"""
        if self.model is None:
            raise ValueError("Model needs to be trained first")
        
        processed_data = self.preprocess_data(df)
        scaled_data = self.scaler.transform(processed_data)
        
        current_sequence = scaled_data[-self.look_back:]
        last_date = processed_data.index[-1]
        
        predictions_scaled = [] 
        
        for i in range(steps):
            current_sequence_reshaped = current_sequence.reshape(1, self.look_back, self.n_features)
            
            next_pred_scaled = self.model.predict(current_sequence_reshaped, verbose=0)
            predictions_scaled.append(next_pred_scaled[0])
            
            # Construct the next input row
            next_date = last_date + pd.DateOffset(weeks=i+1)
            next_week = next_date.isocalendar().week
            
            next_week_sin = np.sin(2 * np.pi * next_week / 52.0)
            next_week_cos = np.cos(2 * np.pi * next_week / 52.0)
            
            new_row_features = [next_week_sin, next_week_cos]
            new_row = np.concatenate((next_pred_scaled[0], new_row_features))
            
            current_sequence = np.append(current_sequence[1:], [new_row], axis=0)
        
        # Inverse Transform
        predictions_scaled = np.array(predictions_scaled)
        
        future_week_features = []
        for i in range(steps):
            next_date = last_date + pd.DateOffset(weeks=i+1)
            next_week = next_date.isocalendar().week
            future_week_features.append([
                np.sin(2 * np.pi * next_week / 52.0),
                np.cos(2 * np.pi * next_week / 52.0)
            ])
        
        future_week_features = np.array(future_week_features)
        
        full_predictions_scaled = np.concatenate((predictions_scaled, future_week_features), axis=1)
        inversed_full = self.scaler.inverse_transform(full_predictions_scaled)
        final_predictions = inversed_full[:, :2] 
        
        return final_predictions, last_date

def format_predictions(predictions, last_date):
    """Format predictions for display (handles weeks)"""
    future_weeks = []
    
    for i in range(len(predictions)):
        future_date = last_date + pd.DateOffset(weeks=i+1)
        future_weeks.append({
            'week_ending': future_date.strftime('%Y-%m-%d'), 
            'cold_percentage': round(max(0, min(100, predictions[i][0])), 2),
            'flu_percentage': round(max(0, min(100, predictions[i][1])), 2)
        })
    
    return future_weeks

# --- THIS IS THE MODIFIED FUNCTION YOU REQUESTED ---
def generate_pharma_insights(weekly_predictions):
    """Generates production & marketing insights from weekly forecasts"""
    
    detailed_forecast = []
    peak_flu = {'week': 'N/A', 'val': -1}
    peak_cold = {'week': 'N/A', 'val': -1}
    
    # Define baseline supply units
    BASE_COLD_SUPPLY = 100000 
    BASE_FLU_SUPPLY = 150000

    for pred in weekly_predictions:
        week_data = pred.copy()
        flu = week_data['flu_percentage']
        cold = week_data['cold_percentage']

        # Find peak weeks
        if flu > peak_flu['val']:
            peak_flu['val'] = flu
            peak_flu['week'] = week_data['week_ending']
        
        if cold > peak_cold['val']:
            peak_cold['val'] = cold
            peak_cold['week'] = week_data['week_ending']

        # --- NEW: Calculate supply values ---
        cold_supply = BASE_COLD_SUPPLY
        flu_supply = BASE_FLU_SUPPLY

        # Cold supply logic
        if cold > 60:
            cold_supply *= 2.0  # 100% increase
        elif cold > 40:
            cold_supply *= 1.5  # 50% increase
            
        # Flu supply logic
        if flu > 40:
            flu_supply *= 3.0  # 200% increase
        elif flu > 20:
            flu_supply *= 2.0  # 100% increase

        # Format as "150k" or "300k"
        cold_supply_str = f"{int(cold_supply / 1000)}k units"
        flu_supply_str = f"{int(flu_supply / 1000)}k units"

        # This is the new recommendation text
        rec = f"Supply: {cold_supply_str} (Cold), {flu_supply_str} (Flu)"
            
        week_data['recommendation'] = rec
        detailed_forecast.append(week_data)

    # Create summary insights
    prod_insight = f"Production should scale to meet forecasted peak demand around {peak_cold['week']} (Cold) and {peak_flu['week']} (Flu)."
    mark_insight = f"Marketing campaigns should align with rising trends, starting 4-6 weeks before peak demand. Focus on {peak_flu['week']} for flu campaigns."

    return {
        'production_insight': prod_insight,
        'marketing_insight': mark_insight,
        'detailed_forecast': detailed_forecast
    }

