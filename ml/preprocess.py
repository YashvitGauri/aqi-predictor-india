import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# ── Column rename map ────────────────────────────────────────────────────────
COLUMN_MAP = {
    'Date'  : 'date',
    'City'  : 'city',
    'PM2.5' : 'pm25',
    'PM10'  : 'pm10',
    'NO2'   : 'no2',
    'SO2'   : 'so2',
    'CO'    : 'co',
    'O3'    : 'o3',
    'AQI'   : 'aqi_raw',   # keep raw but RECOMPUTE aqi below
}

POLLUTANTS    = ['pm25', 'pm10', 'no2', 'so2', 'co', 'o3']
REQUIRED_COLS = ['date', 'city', 'pm25', 'pm10', 'no2', 'so2', 'co', 'o3', 'aqi']

# ── CPCB AQI breakpoints ─────────────────────────────────────────────────────
# Source: Central Pollution Control Board AQI Technical Document
CPCB_BREAKPOINTS = {
    'pm25': [(0,30,0,50),(30,60,51,100),(60,90,101,200),
             (90,120,201,300),(120,250,301,400),(250,380,401,500)],
    'pm10': [(0,50,0,50),(50,100,51,100),(100,250,101,200),
             (250,350,201,300),(350,430,301,400),(430,600,401,500)],
    'no2':  [(0,40,0,50),(40,80,51,100),(80,180,101,200),
             (180,280,201,300),(280,400,301,400),(400,800,401,500)],
    'so2':  [(0,40,0,50),(40,80,51,100),(80,380,101,200),
             (380,800,201,300),(800,1600,301,400),(1600,2100,401,500)],
    'co':   [(0,1,0,50),(1,2,51,100),(2,10,101,200),
             (10,17,201,300),(17,34,301,400),(34,40,401,500)],
    'o3':   [(0,50,0,50),(50,100,51,100),(100,168,101,200),
             (168,208,201,300),(208,748,301,400),(748,1000,401,500)],
}


def _sub_index(value, breakpoints):
    """CPCB linear interpolation sub-index for a single pollutant."""
    if pd.isna(value) or value < 0:
        return np.nan
    for (clo, chi, ilo, ihi) in breakpoints:
        if clo <= value <= chi:
            return ilo + (value - clo) / (chi - clo) * (ihi - ilo)
    return 500.0  # above highest breakpoint


def _compute_aqi_row(row):
    """
    Recompute AQI as max sub-index across available pollutants.
    Replaces the pre-computed AQI from Kaggle which has data-quality errors
    (Ahmedabad CO recorded in wrong units inflates its AQI to 2049).
    """
    sub_indices = []
    for poll, bps in CPCB_BREAKPOINTS.items():
        val = row.get(poll, np.nan)
        si = _sub_index(val, bps)
        if not pd.isna(si):
            sub_indices.append(si)
    return round(max(sub_indices), 1) if sub_indices else np.nan


def _fix_co_unit_error(df):
    """
    The Ahmedabad CO column in the Kaggle dataset is ~19x higher than every
    other city (mean 22 mg/m3 vs ~1.2 mg/m3 for all others).
    Real CPCB data for Ahmedabad shows CO of 1-3 mg/m3.
    The Ahmedabad sensor values were recorded in a different unit.
    Fix: divide by 10 to normalise with rest of dataset.
    """
    if 'co' not in df.columns:
        return df
    other_mean = df[df['city'] != 'Ahmedabad']['co'].mean()
    ahm_mean   = df[df['city'] == 'Ahmedabad']['co'].mean()
    if ahm_mean > other_mean * 5:   # only apply when discrepancy is clear
        df.loc[df['city'] == 'Ahmedabad', 'co'] /= 10
    return df


def _combine_datasets(filepath, extended_path=None):
    """Merge Kaggle base dataset with optional extended 2021-2025 dataset."""
    dfs = []

    df_base = pd.read_csv(filepath)
    df_base = df_base.rename(columns={k: v for k, v in COLUMN_MAP.items()
                                       if k in df_base.columns})
    dfs.append(df_base)

    if extended_path:
        import os
        if os.path.exists(extended_path):
            df_ext = pd.read_csv(extended_path)
            if 'aqi' in df_ext.columns:
                df_ext = df_ext.rename(columns={'aqi': 'aqi_raw'})
            df_ext = df_ext.rename(columns={k: v for k, v in COLUMN_MAP.items()
                                             if k in df_ext.columns})
            dfs.append(df_ext)

    df = pd.concat(dfs, ignore_index=True)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').drop_duplicates(subset=['city', 'date'], keep='last')
    return df


def load_and_preprocess(filepath, extended_path=None):
    """
    Load, clean, and feature-engineer AQI data.

    Data-quality fixes applied:
      1. Ahmedabad CO unit error corrected (divided by 10).
      2. AQI recomputed from pollutants via official CPCB formula.
         This removes the erroneous pre-computed AQI values (up to 2049)
         and makes Delhi correctly appear as most polluted city.
      3. Missing pollutant values filled city-wise then globally.

    Returns: df, le_city, le_season
    """
    df = _combine_datasets(filepath, extended_path)

    for col in POLLUTANTS + ['aqi_raw']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Step 1: Fix Ahmedabad CO unit error
    df = _fix_co_unit_error(df)

    # Step 2: Fill missing pollutant values
    for col in POLLUTANTS:
        if col in df.columns:
            df[col] = df.groupby('city')[col].transform(
                lambda x: x.fillna(x.median()))
            df[col] = df[col].fillna(df[col].median())

    # Step 3: Recompute AQI from pollutants using CPCB formula
    df['aqi'] = df.apply(_compute_aqi_row, axis=1)

    # Fall back to raw AQI where recomputed is NaN (too many missing pollutants)
    if 'aqi_raw' in df.columns:
        fallback_mask = df['aqi'].isna() & df['aqi_raw'].notna()
        df.loc[fallback_mask, 'aqi'] = df.loc[fallback_mask, 'aqi_raw'].clip(upper=500)

    # Fill remaining gaps and hard-cap at 500
    df['aqi'] = df.groupby('city')['aqi'].transform(lambda x: x.fillna(x.median()))
    df['aqi'] = df['aqi'].fillna(df['aqi'].median())
    df['aqi'] = df['aqi'].clip(upper=500)

    df = df.dropna(subset=REQUIRED_COLS).reset_index(drop=True)

    # Step 4: Sort by city + date (required for lag features)
    df = df.sort_values(['city', 'date']).reset_index(drop=True)

    # Step 5: Time features
    df['month']       = df['date'].dt.month
    df['year']        = df['date'].dt.year
    df['day_of_week'] = df['date'].dt.dayofweek
    df['season']      = df['month'].map({
        12: 'Winter', 1: 'Winter', 2: 'Winter',
        3:  'Spring',  4: 'Spring', 5: 'Spring',
        6:  'Summer',  7: 'Summer', 8: 'Summer',
        9:  'Monsoon', 10:'Monsoon',11:'Monsoon'
    })

    # Step 6: AQI category label
    df['aqi_category'] = df['aqi'].apply(aqi_category)

    # Step 7: Lag features
    df['aqi_lag1']     = df.groupby('city')['aqi'].shift(1)
    df['aqi_lag3']     = df.groupby('city')['aqi'].shift(3)
    df['aqi_rolling3'] = df.groupby('city')['aqi'].transform(
                             lambda x: x.shift(1).rolling(3).mean())

    df = df.dropna().reset_index(drop=True)

    # Step 8: Encode categoricals
    le_city   = LabelEncoder()
    le_season = LabelEncoder()
    df['city_encoded']   = le_city.fit_transform(df['city'])
    df['season_encoded'] = le_season.fit_transform(df['season'])

    return df, le_city, le_season


def aqi_category(val):
    """Map numeric AQI to CPCB category string."""
    if val <= 50:    return 'Good'
    elif val <= 100: return 'Satisfactory'
    elif val <= 200: return 'Moderate'
    elif val <= 300: return 'Poor'
    elif val <= 400: return 'Very Poor'
    else:            return 'Severe'
