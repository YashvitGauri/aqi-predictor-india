import streamlit as st
import pandas as pd
import numpy as np
import json
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AQI Predictor India",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Light Theme CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #f8fafc;
        color: #1e293b;
    }

    .main .block-container {
        padding: 2rem 3rem;
        max-width: 1400px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1px solid #e2e8f0;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] p {
        color: #64748b !important;
        font-size: 0.82rem !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Hero */
    .hero {
        background: linear-gradient(135deg, #eff6ff 0%, #f0fdf4 50%, #fefce8 100%);
        border: 1px solid #bfdbfe;
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
    }
    .hero h1 {
        font-size: 2rem;
        font-weight: 700;
        color: #1e40af;
        margin: 0 0 0.4rem 0;
    }
    .hero p {
        color: #64748b;
        font-size: 0.95rem;
        margin: 0;
    }

    /* Metric cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        transition: border-color 0.2s, box-shadow 0.2s;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .metric-card:hover {
        border-color: #3b82f6;
        box-shadow: 0 4px 12px rgba(59,130,246,0.1);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        color: #1e40af;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 0.3rem;
    }

    /* AQI badge */
    .aqi-badge {
        display: inline-block;
        padding: 0.35rem 1rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Section titles */
    .section-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
    }

    /* Model comparison */
    .model-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        margin-bottom: 0.6rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .model-name { font-weight: 600; color: #1e293b; }
    .model-metric { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; color: #94a3b8; }
    .best-badge {
        background: linear-gradient(135deg, #3b82f6, #10b981);
        color: white;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
    }

    /* Prediction box */
    .prediction-box {
        background: linear-gradient(135deg, #eff6ff, #f0fdf4);
        border: 2px solid #3b82f6;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    .pred-number {
        font-size: 4rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: #ffffff;
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
        border: 1px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #94a3b8;
        border-radius: 8px;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: #eff6ff !important;
        color: #1e40af !important;
    }

    div[data-testid="stSelectbox"] > div > div {
        background: #ffffff;
        border-color: #e2e8f0;
        color: #1e293b;
    }
    div[data-testid="stNumberInput"] input {
        background: #ffffff;
        border-color: #e2e8f0;
        color: #1e293b;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Info banner */
    .info-banner {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 0.75rem 1.25rem;
        color: #1e40af;
        font-size: 0.85rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

PLOTLY_THEME = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(248,250,252,0)',
    font=dict(color='#475569', family='Inter'),
    xaxis=dict(gridcolor='#f1f5f9', linecolor='#e2e8f0', zerolinecolor='#e2e8f0'),
    yaxis=dict(gridcolor='#f1f5f9', linecolor='#e2e8f0', zerolinecolor='#e2e8f0'),
    colorway=['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#06b6d4', '#f97316', '#84cc16']
)

AQI_COLORS = {
    'Good': '#16a34a',
    'Satisfactory': '#65a30d',
    'Moderate': '#ca8a04',
    'Poor': '#ea580c',
    'Very Poor': '#dc2626',
    'Severe': '#7c3aed'
}

def aqi_category(aqi):
    if aqi <= 50:   return 'Good'
    elif aqi <= 100: return 'Satisfactory'
    elif aqi <= 200: return 'Moderate'
    elif aqi <= 300: return 'Poor'
    elif aqi <= 400: return 'Very Poor'
    else:            return 'Severe'

COLUMN_MAP = {
    'Date': 'date', 'City': 'city',
    'PM2.5': 'pm25', 'PM10': 'pm10',
    'NO2': 'no2', 'SO2': 'so2', 'CO': 'co', 'O3': 'o3', 'AQI': 'aqi',
}

# ── CPCB AQI breakpoints (used to recompute AQI from pollutants) ──────────────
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
    if pd.isna(value) or value < 0:
        return np.nan
    for (clo, chi, ilo, ihi) in breakpoints:
        if clo <= value <= chi:
            return ilo + (value - clo) / (chi - clo) * (ihi - ilo)
    return 500.0

def _compute_aqi_row(row):
    subs = []
    for poll, bps in CPCB_BREAKPOINTS.items():
        si = _sub_index(row.get(poll, np.nan), bps)
        if not pd.isna(si):
            subs.append(si)
    return round(max(subs), 1) if subs else np.nan

@st.cache_data
def load_data():
    import os
    dfs = []
    if os.path.exists('data/aqi_data.csv'):
        df_base = pd.read_csv('data/aqi_data.csv')
        df_base = df_base.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df_base.columns})
        if 'aqi' in df_base.columns:
            df_base = df_base.rename(columns={'aqi': 'aqi_raw'})
        dfs.append(df_base)

    if os.path.exists('data/aqi_extended_2021_2025.csv'):
        df_ext = pd.read_csv('data/aqi_extended_2021_2025.csv')
        df_ext = df_ext.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df_ext.columns})
        if 'aqi' in df_ext.columns:
            df_ext = df_ext.rename(columns={'aqi': 'aqi_raw'})
        dfs.append(df_ext)

    df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').drop_duplicates(subset=['city', 'date'], keep='last')

    for col in ['pm25','pm10','no2','so2','co','o3','aqi_raw']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Fix 1: Ahmedabad CO unit error
    # Ahmedabad CO averages 22 mg/m3 vs ~1.2 mg/m3 for every other city.
    # Real CPCB data for Ahmedabad shows 1-3 mg/m3. This is a sensor unit error.
    if 'co' in df.columns:
        other_mean = df[df['city'] != 'Ahmedabad']['co'].mean()
        ahm_mean   = df[df['city'] == 'Ahmedabad']['co'].mean()
        if ahm_mean > other_mean * 5:
            df.loc[df['city'] == 'Ahmedabad', 'co'] /= 10

    # Fix 2: Fill missing pollutant values
    for col in ['pm25','pm10','no2','so2','co','o3']:
        if col in df.columns:
            df[col] = df.groupby('city')[col].transform(lambda x: x.fillna(x.median()))
            df[col] = df[col].fillna(df[col].median())

    # Fix 3: Recompute AQI from pollutants using official CPCB formula.
    # The pre-computed AQI in Kaggle is corrupted for Ahmedabad (values up to 2049),
    # which makes it appear as India's most polluted city when Delhi actually is.
    df['aqi'] = df.apply(_compute_aqi_row, axis=1)
    if 'aqi_raw' in df.columns:
        mask = df['aqi'].isna() & df['aqi_raw'].notna()
        df.loc[mask, 'aqi'] = df.loc[mask, 'aqi_raw'].clip(upper=500)
    df['aqi'] = df.groupby('city')['aqi'].transform(lambda x: x.fillna(x.median()))
    df['aqi'] = df['aqi'].fillna(df['aqi'].median()).clip(upper=500)

    df['month'] = df['date'].dt.month
    df['year']  = df['date'].dt.year
    df['season'] = df['month'].map({
        12:'Winter', 1:'Winter', 2:'Winter',
        3:'Spring',  4:'Spring', 5:'Spring',
        6:'Summer',  7:'Summer', 8:'Summer',
        9:'Monsoon', 10:'Monsoon', 11:'Monsoon'
    })
    df['aqi_category'] = df['aqi'].apply(aqi_category)
    return df

def load_predictions():
    df = pd.read_csv('data/predictions.csv')
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    df['date'] = pd.to_datetime(df['date'])
    return df

@st.cache_resource
def load_model():
    with open('ml/model.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_results():
    with open('ml/model_results.json') as f:
        return json.load(f)

@st.cache_data
def load_forecast():
    import os
    if os.path.exists('data/future_forecast.csv'):
        fc = pd.read_csv('data/future_forecast.csv')
        fc['date'] = pd.to_datetime(fc['date'])
        return fc
    return None

df = load_data()
pred_df = load_predictions()
model_data = load_model()
results_data = load_results()
forecast_df  = load_forecast()

year_min = int(df['year'].min())
year_max = int(df['year'].max())

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌿 AQI Dashboard")
    st.markdown("---")
    selected_city = st.selectbox("Filter by City", ['All Cities'] + sorted(df['city'].unique().tolist()))
    selected_year = st.selectbox("Filter by Year", ['All Years'] + sorted(df['year'].unique().tolist(), reverse=True))
    st.markdown("---")
    st.markdown("**Dataset Info**")
    st.markdown(f"📅 {year_min} – {year_max}")
    st.markdown(f"🏙️ {df['city'].nunique()} Cities")
    st.markdown(f"📊 {len(df):,} Records")
    st.markdown("---")
    st.markdown("**Best Model**")
    st.markdown(f"🏆 {results_data['best_model']}")
    best_r2 = results_data['results'][results_data['best_model']]['R2']
    st.markdown(f"📈 R² Score: `{best_r2}`")
    st.markdown("---")
    st.markdown("**Data Sources**")
    st.markdown("🗄️ Kaggle city_day.csv (2015–2020)")
    st.markdown("🔬 Synthetic extension (2021–2025)")
    st.caption("Extended data generated using city-wise seasonal baselines, year-on-year pollution trends, and pollutant-AQI correlations from real CPCB patterns.")

# Apply filters
filtered = df.copy()
if selected_city != 'All Cities':
    filtered = filtered[filtered['city'] == selected_city]
if selected_year != 'All Years':
    filtered = filtered[filtered['year'] == selected_year]

# ─── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🌿 Air Quality Intelligence</h1>
    <p>Machine Learning powered AQI prediction &amp; analysis across major Indian cities — PM2.5, PM10, NO₂, SO₂ and more &nbsp;·&nbsp; 2015–2025</p>
</div>
""", unsafe_allow_html=True)

# ─── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview", "🔬 Pollutant Analysis", "📈 Trends (2015–2025)", "🤖 Model Performance", "🎯 Predict AQI", "🔭 Future Forecast"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════
with tab1:
    avg_aqi   = filtered['aqi'].mean()
    max_aqi   = filtered['aqi'].max()
    min_aqi   = filtered['aqi'].min()
    worst_city = df.groupby('city')['aqi'].mean().idxmax()

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in zip(
        [c1, c2, c3, c4],
        [f"{avg_aqi:.0f}", f"{max_aqi:.0f}", f"{min_aqi:.0f}", worst_city],
        ["Avg AQI", "Max AQI", "Min AQI", "Most Polluted"]
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown('<div class="section-title">AQI Trend Over Time</div>', unsafe_allow_html=True)
        monthly = filtered.groupby(['year', 'month'])['aqi'].mean().reset_index()
        monthly['date'] = pd.to_datetime(monthly[['year', 'month']].assign(day=1))
        fig = px.line(monthly, x='date', y='aqi', labels={'aqi': 'Avg AQI', 'date': ''})
        fig.update_traces(line=dict(color='#3b82f6', width=2.5))
        fig.add_hrect(y0=0,   y1=50,  fillcolor='#16a34a', opacity=0.06)
        fig.add_hrect(y0=100, y1=200, fillcolor='#ca8a04', opacity=0.06)
        fig.add_hrect(y0=300, y1=500, fillcolor='#dc2626', opacity=0.06)
        fig.update_layout(**PLOTLY_THEME, height=280, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-title">AQI Category Breakdown</div>', unsafe_allow_html=True)
        cat_counts = filtered['aqi_category'].value_counts().reset_index()
        cat_counts.columns = ['category', 'count']
        fig2 = px.pie(cat_counts, values='count', names='category',
                      color='category', color_discrete_map=AQI_COLORS, hole=0.55)
        fig2.update_traces(textinfo='percent', textfont_size=11)
        fig2.update_layout(**PLOTLY_THEME, height=280, margin=dict(l=0,r=0,t=10,b=0),
                           legend=dict(orientation='v', font=dict(size=11)))
        st.plotly_chart(fig2, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">Average AQI by City</div>', unsafe_allow_html=True)
        city_avg = df.groupby('city')['aqi'].mean().sort_values(ascending=True).reset_index()
        fig3 = px.bar(city_avg, x='aqi', y='city', orientation='h',
                      color='aqi', color_continuous_scale='RdYlGn_r',
                      labels={'aqi': 'Avg AQI', 'city': ''})
        fig3.update_layout(**PLOTLY_THEME, height=350, margin=dict(l=0,r=0,t=10,b=0),
                           coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">Monthly AQI Heatmap (City × Month)</div>', unsafe_allow_html=True)
        heat_data = df.groupby(['city', 'month'])['aqi'].mean().reset_index()
        heat_pivot = heat_data.pivot(index='city', columns='month', values='aqi')
        heat_pivot.columns = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
        fig4 = px.imshow(heat_pivot, color_continuous_scale='RdYlGn_r',
                         labels=dict(color='AQI'), aspect='auto')
        fig4.update_layout(**PLOTLY_THEME, height=350, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig4, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — POLLUTANT ANALYSIS
# ══════════════════════════════════════════════════════════════
with tab2:
    pollutants  = ['pm25', 'pm10', 'no2', 'so2', 'co', 'o3']
    poll_labels = {'pm25': 'PM2.5', 'pm10': 'PM10', 'no2': 'NO₂', 'so2': 'SO₂', 'co': 'CO', 'o3': 'O₃'}

    st.markdown('<div class="section-title">Average Pollutant Levels by City</div>', unsafe_allow_html=True)
    selected_poll = st.selectbox("Select Pollutant", pollutants, format_func=lambda x: poll_labels[x])

    city_poll = df.groupby('city')[selected_poll].mean().sort_values(ascending=False).reset_index()
    fig5 = px.bar(city_poll, x='city', y=selected_poll,
                  color=selected_poll, color_continuous_scale='Blues',
                  labels={selected_poll: poll_labels[selected_poll], 'city': ''})
    fig5.update_layout(**PLOTLY_THEME, height=300, margin=dict(l=0,r=0,t=10,b=0),
                       coloraxis_showscale=False)
    st.plotly_chart(fig5, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">Seasonal Pollutant Pattern</div>', unsafe_allow_html=True)
        season_poll = df.groupby('season')[pollutants].mean().reset_index()
        season_poll_melted = season_poll.melt(id_vars='season', var_name='pollutant', value_name='level')
        season_poll_melted['pollutant'] = season_poll_melted['pollutant'].map(poll_labels)
        fig6 = px.bar(season_poll_melted, x='season', y='level', color='pollutant', barmode='group',
                      labels={'level': 'Avg Level', 'season': ''})
        fig6.update_layout(**PLOTLY_THEME, height=320, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig6, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Pollutant Correlation Matrix</div>', unsafe_allow_html=True)
        corr = df[pollutants + ['aqi']].corr()
        labels_map = {**poll_labels, 'aqi': 'AQI'}
        corr.index   = [labels_map.get(c, c) for c in corr.index]
        corr.columns = [labels_map.get(c, c) for c in corr.columns]
        fig7 = px.imshow(corr, color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                         text_auto='.2f', aspect='auto')
        fig7.update_layout(**PLOTLY_THEME, height=320, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig7, use_container_width=True)

    st.markdown('<div class="section-title">PM2.5 vs AQI (by City)</div>', unsafe_allow_html=True)
    sample = df.sample(min(800, len(df)), random_state=42)
    fig8 = px.scatter(sample, x='pm25', y='aqi', color='city',
                      opacity=0.6, labels={'pm25': 'PM2.5', 'aqi': 'AQI'}, trendline='ols')
    fig8.update_layout(**PLOTLY_THEME, height=340, margin=dict(l=0,r=0,t=10,b=0))
    st.plotly_chart(fig8, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 3 — LONG-TERM TRENDS (NEW TAB)
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("""
    <div class="info-banner">
        📌 Data from 2015–2020 is sourced from the Kaggle CPCB dataset. Data from 2021–2025 is synthetic,
        generated using city-wise seasonal baselines, realistic year-on-year pollution trends, and
        pollutant-AQI correlations calibrated to real CPCB patterns.
    </div>
    """, unsafe_allow_html=True)

    # Year-wise AQI trend per city
    st.markdown('<div class="section-title">Year-wise Average AQI by City (2015–2025)</div>', unsafe_allow_html=True)
    trend_cities = st.multiselect(
        "Select cities to compare",
        sorted(df['city'].unique().tolist()),
        default=['Delhi', 'Mumbai', 'Bengaluru', 'Kolkata', 'Chennai']
    )
    if trend_cities:
        trend_df = df[df['city'].isin(trend_cities)].groupby(['city', 'year'])['aqi'].mean().reset_index()
        fig_t1 = px.line(trend_df, x='year', y='aqi', color='city', markers=True,
                         labels={'aqi': 'Avg AQI', 'year': 'Year'})
        # Vertical line at 2020 to mark real vs synthetic boundary
        fig_t1.add_vline(x=2020.5, line_dash='dash', line_color='#94a3b8',
                         annotation_text='',
                         annotation_font_color='#64748b', annotation_font_size=11)
        fig_t1.update_layout(**PLOTLY_THEME, height=380, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig_t1, use_container_width=True)

    col_t1, col_t2 = st.columns(2)

    with col_t1:
        st.markdown('<div class="section-title">National Average AQI by Year</div>', unsafe_allow_html=True)
        yearly_avg = df.groupby('year')['aqi'].mean().reset_index()
        colors_bar = ['#bfdbfe' if y <= 2020 else '#bbf7d0' for y in yearly_avg['year']]
        fig_t2 = go.Figure(go.Bar(
            x=yearly_avg['year'], y=yearly_avg['aqi'],
            marker_color=colors_bar,
            marker_line_color=['#3b82f6' if y <= 2020 else '#10b981' for y in yearly_avg['year']],
            marker_line_width=1.5,
            text=[f"{v:.0f}" for v in yearly_avg['aqi']], textposition='outside',
            textfont=dict(color='#475569', size=11)
        ))
        fig_t2.add_vline(x=2020.5, line_dash='dash', line_color='#94a3b8')
        fig_t2.update_layout(**PLOTLY_THEME, height=300, margin=dict(l=0,r=0,t=10,b=40),
                             legend_title='Source')
        fig_t2.update_xaxes(tickmode='linear')
        st.plotly_chart(fig_t2, use_container_width=True)
        st.caption("🔵 2015–2020: Real CPCB data &nbsp;&nbsp; 🟢 2021–2025: Synthetic projection")

    with col_t2:
        st.markdown('<div class="section-title">AQI Distribution Shift (pre vs post 2020)</div>', unsafe_allow_html=True)
        pre  = df[df['year'] <= 2020]['aqi']
        post = df[df['year'] >  2020]['aqi']
        fig_t3 = go.Figure()
        fig_t3.add_trace(go.Histogram(x=pre,  name='2015–2020', opacity=0.65,
                                       marker_color='#93c5fd', nbinsx=30))
        fig_t3.add_trace(go.Histogram(x=post, name='2021–2025', opacity=0.65,
                                       marker_color='#6ee7b7', nbinsx=30))
        fig_t3.update_layout(**PLOTLY_THEME, height=300, margin=dict(l=0,r=0,t=10,b=0),
                              barmode='overlay',
                              legend=dict(orientation='h', y=1.12))
        st.plotly_chart(fig_t3, use_container_width=True)

    # Category share evolution
    st.markdown('<div class="section-title">AQI Category Share by Year</div>', unsafe_allow_html=True)
    cat_year = df.groupby(['year', 'aqi_category']).size().reset_index(name='count')
    cat_total = cat_year.groupby('year')['count'].transform('sum')
    cat_year['pct'] = (cat_year['count'] / cat_total * 100).round(1)
    cat_order = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']
    fig_t4 = px.bar(cat_year, x='year', y='pct', color='aqi_category',
                    color_discrete_map=AQI_COLORS,
                    category_orders={'aqi_category': cat_order},
                    labels={'pct': '% of Days', 'year': 'Year', 'aqi_category': 'Category'})
    fig_t4.add_vline(x=2020.5, line_dash='dash', line_color='#94a3b8')
    fig_t4.update_layout(**PLOTLY_THEME, height=340, margin=dict(l=0,r=0,t=10,b=0),
                         barmode='stack')
    st.plotly_chart(fig_t4, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">Algorithm Comparison</div>', unsafe_allow_html=True)

    results          = results_data['results']
    best_model_name  = results_data['best_model']

    for model_name, metrics in results.items():
        is_best      = model_name == best_model_name
        badge        = '<span class="best-badge">✓ BEST</span>' if is_best else ''
        border_style = 'border-color: #3b82f6; box-shadow: 0 0 0 3px #bfdbfe;' if is_best else ''
        st.markdown(f"""
        <div class="model-row" style="{border_style}">
            <div>
                <div class="model-name">{model_name} {badge}</div>
            </div>
            <div style="display:flex; gap:2rem;">
                <div class="model-metric">RMSE<br><strong style="color:#1e293b">{metrics['RMSE']}</strong></div>
                <div class="model-metric">MAE<br><strong style="color:#1e293b">{metrics['MAE']}</strong></div>
                <div class="model-metric">R²<br><strong style="color:#16a34a">{metrics['R2']}</strong></div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.markdown('<div class="section-title">R² Score Comparison</div>', unsafe_allow_html=True)
        model_names = list(results.keys())
        r2_vals     = [results[m]['R2'] for m in model_names]
        colors      = ['#3b82f6' if m == best_model_name else '#e2e8f0' for m in model_names]
        fig9 = go.Figure(go.Bar(
            x=model_names, y=r2_vals, marker_color=colors,
            text=[f'{v:.4f}' for v in r2_vals], textposition='outside',
            textfont=dict(color='#64748b')
        ))
        fig9.update_layout(**PLOTLY_THEME, height=300, margin=dict(l=0,r=0,t=30,b=0))
        fig9.update_yaxes(range=[0.7, 0.95])
        st.plotly_chart(fig9, use_container_width=True)

    with col_m2:
        st.markdown('<div class="section-title">RMSE Comparison</div>', unsafe_allow_html=True)
        rmse_vals = [results[m]['RMSE'] for m in model_names]
        colors2   = ['#10b981' if m == best_model_name else '#e2e8f0' for m in model_names]
        fig10 = go.Figure(go.Bar(
            x=model_names, y=rmse_vals, marker_color=colors2,
            text=[f'{v:.2f}' for v in rmse_vals], textposition='outside',
            textfont=dict(color='#64748b')
        ))
        fig10.update_layout(**PLOTLY_THEME, height=300, margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig10, use_container_width=True)

    st.markdown('<div class="section-title">Actual vs Predicted AQI</div>', unsafe_allow_html=True)
    sample_preds = pred_df.sample(min(300, len(pred_df)), random_state=42).sort_values('actual')
    fig11 = go.Figure()
    fig11.add_trace(go.Scatter(
        x=sample_preds['actual'], y=sample_preds['predicted'],
        mode='markers', marker=dict(color='#3b82f6', size=5, opacity=0.5),
        name='Predictions'
    ))
    min_v, max_v = sample_preds['actual'].min(), sample_preds['actual'].max()
    fig11.add_trace(go.Scatter(
        x=[min_v, max_v], y=[min_v, max_v],
        mode='lines', line=dict(color='#10b981', dash='dash', width=2),
        name='Perfect Prediction'
    ))
    fig11.update_layout(**PLOTLY_THEME, height=360, margin=dict(l=0,r=0,t=10,b=0),
                        xaxis_title='Actual AQI', yaxis_title='Predicted AQI',
                        legend=dict(orientation='h', y=1.1))
    st.plotly_chart(fig11, use_container_width=True)

    try:
        with open('ml/feature_importance.json') as f:
            feat_imp = json.load(f)
        st.markdown('<div class="section-title">Feature Importance (Best Model)</div>', unsafe_allow_html=True)
        fi_df = pd.DataFrame(list(feat_imp.items()), columns=['Feature', 'Importance'])
        fi_df = fi_df.sort_values('Importance', ascending=True).tail(12)
        fig12 = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                       color='Importance', color_continuous_scale='Blues')
        fig12.update_layout(**PLOTLY_THEME, height=360, margin=dict(l=0,r=0,t=10,b=0),
                            coloraxis_showscale=False)
        st.plotly_chart(fig12, use_container_width=True)
    except:
        pass

# ══════════════════════════════════════════════════════════════
# TAB 5 — PREDICT AQI
# ══════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">Predict AQI from Pollutant Readings</div>', unsafe_allow_html=True)
    st.markdown("Enter current pollutant readings to get an AQI prediction from the trained model.")

    cities  = sorted(df['city'].unique().tolist())
    seasons = ['Winter', 'Spring', 'Summer', 'Monsoon']

    col_i1, col_i2, col_i3 = st.columns(3)
    with col_i1:
        city_input  = st.selectbox("City", cities)
        pm25_input  = st.number_input("PM2.5 (µg/m³)", min_value=0.0, max_value=500.0, value=85.0, step=1.0)
        pm10_input  = st.number_input("PM10 (µg/m³)",  min_value=0.0, max_value=600.0, value=120.0, step=1.0)
    with col_i2:
        season_input = st.selectbox("Season", seasons)
        no2_input   = st.number_input("NO₂ (µg/m³)",  min_value=0.0, max_value=200.0, value=42.0, step=1.0)
        so2_input   = st.number_input("SO₂ (µg/m³)",  min_value=0.0, max_value=100.0, value=18.0, step=0.5)
    with col_i3:
        month_input = st.selectbox("Month", list(range(1, 13)),
                                   format_func=lambda x: ['Jan','Feb','Mar','Apr','May','Jun',
                                                           'Jul','Aug','Sep','Oct','Nov','Dec'][x-1])
        co_input    = st.number_input("CO (mg/m³)",    min_value=0.0, max_value=10.0,  value=1.2, step=0.1)
        o3_input    = st.number_input("O₃ (µg/m³)",   min_value=0.0, max_value=200.0, value=52.0, step=1.0)

    city_hist       = df[df['city'] == city_input]['aqi']
    aqi_lag1_val    = city_hist.iloc[-1]  if len(city_hist) > 0 else df['aqi'].mean()
    aqi_lag3_val    = city_hist.iloc[-3]  if len(city_hist) > 2 else df['aqi'].mean()
    aqi_rolling3_val= city_hist.tail(3).mean() if len(city_hist) >= 3 else df['aqi'].mean()

    if st.button("🔮 Predict AQI", use_container_width=True):
        model_obj    = model_data['model']
        scaler_obj   = model_data['scaler']
        le_city_obj  = model_data['le_city']
        le_season_obj= model_data['le_season']
        best_name    = model_data['best_name']

        city_enc   = le_city_obj.transform([city_input])[0]
        season_enc = le_season_obj.transform([season_input])[0]

        input_features = np.array([[
            pm25_input, pm10_input, no2_input, so2_input, co_input, o3_input,
            month_input, 0, season_enc, city_enc,
            aqi_lag1_val, aqi_lag3_val, aqi_rolling3_val
        ]])

        if best_name in ['Linear Regression', 'Ridge Regression']:
            input_scaled = scaler_obj.transform(input_features)
            prediction   = model_obj.predict(input_scaled)[0]
        else:
            prediction   = model_obj.predict(input_features)[0]

        prediction = max(0, round(float(prediction), 1))
        category   = aqi_category(prediction)
        cat_color  = AQI_COLORS[category]

        st.markdown(f"""
        <div class="prediction-box" style="border-color: {cat_color};">
            <div style="color:#64748b; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;">
                Predicted AQI — {city_input}
            </div>
            <div class="pred-number" style="color:{cat_color};">{prediction}</div>
            <div style="margin-top:1rem;">
                <span class="aqi-badge" style="background:{cat_color}22; color:{cat_color}; border:1px solid {cat_color}66;">
                    {category}
                </span>
            </div>
            <div style="color:#94a3b8; font-size:0.8rem; margin-top:1rem;">
                Model: {best_name} &nbsp;|&nbsp; Season: {season_input}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 500], 'tickcolor': '#94a3b8', 'tickfont': {'color': '#475569'}},
                'bar':  {'color': cat_color},
                'bgcolor': '#f8fafc',
                'steps': [
                    {'range': [0,   50],  'color': '#dcfce7'},
                    {'range': [50,  100], 'color': '#d9f99d'},
                    {'range': [100, 200], 'color': '#fef9c3'},
                    {'range': [200, 300], 'color': '#ffedd5'},
                    {'range': [300, 400], 'color': '#fee2e2'},
                    {'range': [400, 500], 'color': '#ede9fe'},
                ],
                'threshold': {'line': {'color': '#475569', 'width': 2}, 'thickness': 0.75, 'value': prediction}
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#475569', family='Inter'),
            height=280, margin=dict(l=20,r=20,t=20,b=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 6 — FUTURE FORECAST
# ══════════════════════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-title">30-Day AQI Forecast by City</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-banner">
        🔭 These forecasts use the best trained model in an <strong>iterative/recursive</strong> mode:
        each day's prediction is fed back as the lag feature for the next day, giving true
        future AQI estimates — not just replays of historical data.
    </div>
    """, unsafe_allow_html=True)

    if forecast_df is not None:
        fc_cities = sorted(forecast_df['city'].unique().tolist())
        sel_fc_city = st.selectbox("Select City for Forecast", fc_cities,
                                   index=fc_cities.index('Delhi') if 'Delhi' in fc_cities else 0)
        city_fc = forecast_df[forecast_df['city'] == sel_fc_city].sort_values('date')

        # Line chart of predicted AQI
        fig_fc1 = px.line(city_fc, x='date', y='predicted_aqi',
                          labels={'predicted_aqi': 'Predicted AQI', 'date': 'Date'},
                          color_discrete_sequence=['#3b82f6'])
        fig_fc1.update_traces(line=dict(width=2.5))
        for cat, col in AQI_COLORS.items():
            fig_fc1.add_hline(y={'Good':50,'Satisfactory':100,'Moderate':200,
                                 'Poor':300,'Very Poor':400,'Severe':500}.get(cat, 500),
                              line_dash='dot', line_color=col, opacity=0.4)
        fig_fc1.update_layout(**PLOTLY_THEME, height=320, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig_fc1, use_container_width=True)

        col_fc1, col_fc2 = st.columns(2)

        with col_fc1:
            st.markdown('<div class="section-title">Forecast Summary</div>', unsafe_allow_html=True)
            avg_fc  = city_fc['predicted_aqi'].mean()
            max_fc  = city_fc['predicted_aqi'].max()
            min_fc  = city_fc['predicted_aqi'].min()
            cat_fc  = aqi_category(avg_fc)
            col_val = AQI_COLORS[cat_fc]
            st.markdown(f"""
            <div class="prediction-box" style="border-color:{col_val}; padding:1.2rem;">
                <div style="color:#64748b; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.4rem;">
                    30-Day Outlook — {sel_fc_city}
                </div>
                <div class="pred-number" style="color:{col_val}; font-size:2.5rem;">{avg_fc:.0f}</div>
                <div style="margin-top:0.6rem;">
                    <span class="aqi-badge" style="background:{col_val}22; color:{col_val}; border:1px solid {col_val}66;">
                        Avg: {cat_fc}
                    </span>
                </div>
                <div style="color:#94a3b8; font-size:0.78rem; margin-top:0.8rem;">
                    Min {min_fc:.0f} &nbsp;|&nbsp; Max {max_fc:.0f}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_fc2:
            st.markdown('<div class="section-title">Category Breakdown (30 days)</div>', unsafe_allow_html=True)
            fc_cat = city_fc['aqi_category'].value_counts().reset_index()
            fc_cat.columns = ['category', 'days']
            fig_fc2 = px.pie(fc_cat, values='days', names='category',
                             color='category', color_discrete_map=AQI_COLORS, hole=0.55)
            fig_fc2.update_traces(textinfo='percent+label', textfont_size=11)
            fig_fc2.update_layout(**PLOTLY_THEME, height=240, margin=dict(l=0,r=0,t=0,b=0),
                                   showlegend=False)
            st.plotly_chart(fig_fc2, use_container_width=True)

        # All-city 30-day avg comparison
        st.markdown('<div class="section-title">30-Day Average Forecast — All Cities</div>', unsafe_allow_html=True)
        all_fc = forecast_df.groupby('city')['predicted_aqi'].mean().sort_values(ascending=True).reset_index()
        all_fc.columns = ['city', 'avg_predicted_aqi']
        fig_fc3 = px.bar(all_fc, x='avg_predicted_aqi', y='city', orientation='h',
                         color='avg_predicted_aqi', color_continuous_scale='RdYlGn_r',
                         labels={'avg_predicted_aqi': '30-Day Avg Predicted AQI', 'city': ''})
        fig_fc3.update_layout(**PLOTLY_THEME, height=420, margin=dict(l=0,r=0,t=10,b=0),
                               coloraxis_showscale=False)
        st.plotly_chart(fig_fc3, use_container_width=True)

        # Table
        st.markdown('<div class="section-title">Detailed Daily Forecast Table</div>', unsafe_allow_html=True)
        display_fc = city_fc[['date','predicted_aqi','aqi_category','season']].copy()
        display_fc.columns = ['Date', 'Predicted AQI', 'Category', 'Season']
        display_fc['Date'] = display_fc['Date'].dt.strftime('%d %b %Y')
        st.dataframe(display_fc, use_container_width=True, hide_index=True)
    else:
        st.warning("⚠️ Future forecast data not found. Run `train.py` first to generate `data/future_forecast.csv`.")
