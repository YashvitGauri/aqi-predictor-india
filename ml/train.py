import pandas as pd
import numpy as np
import pickle
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from ml.preprocess import load_and_preprocess

FEATURE_COLS = [
    'pm25', 'pm10', 'no2', 'so2', 'co', 'o3',
    'month', 'day_of_week', 'season_encoded', 'city_encoded',
    'aqi_lag1', 'aqi_lag3', 'aqi_rolling3'
]
TARGET = 'aqi'


def train_and_evaluate():
    # ── Load & combine both datasets ─────────────────────────────────────────
    df, le_city, le_season = load_and_preprocess(
        'data/aqi_data.csv',
        extended_path='data/aqi_extended_2021_2025.csv'   # merged here
    )

    print(f"Dataset: {len(df):,} rows  |  {df['year'].min()}–{df['year'].max()}  |  {df['city'].nunique()} cities")

    X = df[FEATURE_COLS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression':  Ridge(alpha=1.0),
        'Random Forest':     RandomForestRegressor(
                                 n_estimators=100, max_depth=10,
                                 random_state=42, n_jobs=-1),
        'XGBoost':           XGBRegressor(
                                 n_estimators=200, max_depth=6,
                                 learning_rate=0.1, random_state=42,
                                 verbosity=0)
    }

    results        = {}
    trained_models = {}

    for name, model in models.items():
        print(f'Training {name}...')
        if name in ['Linear Regression', 'Ridge Regression']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)
        r2   = r2_score(y_test, y_pred)

        results[name] = {
            'RMSE': round(rmse, 3),
            'MAE':  round(mae,  3),
            'R2':   round(r2,   4)
        }
        trained_models[name] = model
        print(f'  RMSE: {rmse:.2f} | MAE: {mae:.2f} | R²: {r2:.4f}')

    # Best model by R²
    best_name = max(results, key=lambda k: results[k]['R2'])
    print(f'\nBest Model: {best_name}')

    # ── Save best model + artefacts ───────────────────────────────────────────
    best_model = trained_models[best_name]
    os.makedirs('ml', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    with open('ml/model.pkl', 'wb') as f:
        pickle.dump({
            'model':        best_model,
            'scaler':       scaler,
            'le_city':      le_city,
            'le_season':    le_season,
            'best_name':    best_name,
            'feature_cols': FEATURE_COLS,
        }, f)

    with open('ml/model_results.json', 'w') as f:
        json.dump({'results': results, 'best_model': best_name}, f, indent=2)

    # ── Save test predictions for dashboard ──────────────────────────────────
    if best_name in ['Linear Regression', 'Ridge Regression']:
        y_pred_final = best_model.predict(X_test_scaled)
    else:
        y_pred_final = best_model.predict(X_test)

    pred_df = X_test.copy()
    pred_df['actual']    = y_test.values
    pred_df['predicted'] = y_pred_final.round(1)
    pred_df['city']      = df.loc[X_test.index, 'city'].values
    pred_df['date']      = df.loc[X_test.index, 'date'].values
    pred_df.to_csv('data/predictions.csv', index=False)

    # ── Feature importance ────────────────────────────────────────────────────
    if best_name in ['XGBoost', 'Random Forest']:
        importances = best_model.feature_importances_
        feat_imp = dict(zip(FEATURE_COLS, [round(float(i), 4) for i in importances]))
        with open('ml/feature_importance.json', 'w') as f:
            json.dump(feat_imp, f, indent=2)

    # ── Generate 30-day future forecasts per city ─────────────────────────────
    _generate_future_forecast(df, best_model, scaler, le_city, le_season, best_name)

    print('All artifacts saved.')
    return results, best_name


def _generate_future_forecast(df, model, scaler, le_city, le_season, model_name,
                               days_ahead=30):
    """
    Iterative/recursive 30-day AQI forecast for every city.

    For each future day we:
      1. Use the last known pollutant readings from that city (held constant
         as the best available estimate when real forecasts are unavailable).
      2. Update the lag features from the previously predicted AQI values so
         each prediction is grounded in what we just predicted — not stale
         training data. This is what makes it a true *future* predictor.
    """
    from ml.preprocess import aqi_category

    cities    = df['city'].unique()
    last_date = df['date'].max()
    records   = []

    for city in cities:
        city_df = df[df['city'] == city].sort_values('date')
        if len(city_df) < 3:
            continue

        # Seed lag buffer with the last 3 real AQI values
        lag_buffer = list(city_df['aqi'].tail(3).values)  # [t-3, t-2, t-1]

        # Last known pollutant readings
        last_row = city_df.iloc[-1]
        pm25 = last_row['pm25']
        pm10 = last_row['pm10']
        no2  = last_row['no2']
        so2  = last_row['so2']
        co   = last_row['co']
        o3   = last_row['o3']

        city_enc   = le_city.transform([city])[0]

        for d in range(1, days_ahead + 1):
            future_date  = last_date + pd.Timedelta(days=d)
            month        = future_date.month
            day_of_week  = future_date.dayofweek
            season_str   = {12:'Winter',1:'Winter',2:'Winter',
                            3:'Spring',4:'Spring',5:'Spring',
                            6:'Summer',7:'Summer',8:'Summer',
                            9:'Monsoon',10:'Monsoon',11:'Monsoon'}[month]
            season_enc   = le_season.transform([season_str])[0]

            aqi_lag1     = lag_buffer[-1]
            aqi_lag3     = lag_buffer[-3] if len(lag_buffer) >= 3 else lag_buffer[0]
            aqi_rolling3 = np.mean(lag_buffer[-3:])

            feat = np.array([[pm25, pm10, no2, so2, co, o3,
                              month, day_of_week, season_enc, city_enc,
                              aqi_lag1, aqi_lag3, aqi_rolling3]])

            if model_name in ['Linear Regression', 'Ridge Regression']:
                pred_aqi = model.predict(scaler.transform(feat))[0]
            else:
                pred_aqi = model.predict(feat)[0]

            pred_aqi = float(np.clip(round(pred_aqi, 1), 0, 500))
            lag_buffer.append(pred_aqi)   # feed prediction back as next lag

            records.append({
                'city':         city,
                'date':         future_date.strftime('%Y-%m-%d'),
                'predicted_aqi': pred_aqi,
                'aqi_category':  aqi_category(pred_aqi),
                'season':        season_str,
                'month':         month,
            })

    forecast_df = pd.DataFrame(records)
    forecast_df.to_csv('data/future_forecast.csv', index=False)
    print(f'Future 30-day forecast saved: {len(forecast_df)} rows across {len(cities)} cities')
    return forecast_df


if __name__ == '__main__':
    train_and_evaluate()
