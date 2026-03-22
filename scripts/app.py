import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ---- PAGE CONFIG ----
st.set_page_config(
    page_title="National Park Visitation Dashboard",
    page_icon="🏕️",
    layout="wide"
)

# ---- LOAD DATA ----
df = pd.read_csv('../data/master_dataset.csv')
forecast = pd.read_csv('../outputs/forecast.csv')

# ---- HEADER ----
st.title("🏕️ National Park Visitation Dashboard")
st.markdown("**TSA Data Science & Analytics 2025** — Predicting overtourism and undervisitation in U.S. National Parks")
st.divider()

# ---- SIDEBAR FILTERS ----
st.sidebar.header("Filters")
selected_parks = st.sidebar.multiselect(
    "Select Parks",
    options=sorted(df['ParkName'].unique()),
    default=list(df['ParkName'].unique())
)
year_range = st.sidebar.slider(
    "Year Range",
    min_value=int(df['Year'].min()),
    max_value=int(df['Year'].max()),
    value=(2004, 2024)
)

# Filter data
filtered = df[
    (df['ParkName'].isin(selected_parks)) &
    (df['Year'] >= year_range[0]) &
    (df['Year'] <= year_range[1])
]

# ---- ROW 1: KEY METRICS ----
col1, col2, col3, col4 = st.columns(4)
col1.metric("Parks Analyzed", len(selected_parks))
col2.metric("Years of Data", year_range[1] - year_range[0] + 1)
col3.metric("Total Visits", f"{filtered['RecreationVisitors'].sum():,.0f}")
col4.metric("Avg Annual Visits",
            f"{filtered['RecreationVisitors'].mean():,.0f}")

st.divider()

# ---- ROW 2: VISITATION TRENDS ----
st.subheader("📈 Visitation Trends Over Time")

fig_trends = px.line(
    filtered,
    x='Year',
    y='RecreationVisitors',
    color='ParkName',
    markers=True,
    title="Annual Recreation Visitors by Park",
    labels={'RecreationVisitors': 'Recreation Visitors', 'ParkName': 'Park'}
)
fig_trends.update_layout(height=400)
st.plotly_chart(fig_trends, use_container_width=True)

# ---- ROW 3: TWO COLUMNS ----
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🔥 2027 Overtourism & Undervisitation Risk")
    forecast_2027 = forecast[forecast['Year'] ==
                             2027].sort_values('PctOfPeak', ascending=True)

    colors = forecast_2027['Status'].map({
        'Overtourism Risk': 'red',
        'Stable': 'steelblue',
        'Undervisitation Risk': 'orange'
    })

    fig_forecast = px.bar(
        forecast_2027,
        x='PctOfPeak',
        y='ParkName',
        color='Status',
        orientation='h',
        title="% of Historical Peak Visitation (2027 Forecast)",
        color_discrete_map={
            'Overtourism Risk': '#e74c3c',
            'Stable': '#5b8db8',
            'Undervisitation Risk': '#f39c12'
        },
        labels={'PctOfPeak': '% of Historical Peak', 'ParkName': 'Park'}
    )
    fig_forecast.add_vline(x=95, line_dash="dash", line_color="red",
                           annotation_text="Overtourism threshold")
    fig_forecast.add_vline(x=80, line_dash="dash", line_color="orange",
                           annotation_text="Undervisitation threshold")
    fig_forecast.update_layout(height=400)
    st.plotly_chart(fig_forecast, use_container_width=True)

with col_right:
    st.subheader("📊 Socioeconomic Indicators Over Time")
    indicator = st.selectbox(
        "Select Indicator",
        options=['AvgGasPrice', 'AvgUnemployment',
                 'AvgTemp', 'AvgPrecip', 'AvgTrendsScore'],
        format_func=lambda x: {
            'AvgGasPrice': 'Avg Gas Price ($/gal)',
            'AvgUnemployment': 'Avg Unemployment (%)',
            'AvgTemp': 'Avg Temperature (°F)',
            'AvgPrecip': 'Avg Precipitation (in)',
            'AvgTrendsScore': 'Google Trends Score'
        }[x]
    )

    indicator_df = filtered.groupby('Year')[indicator].mean().reset_index()
    fig_indicator = px.line(
        indicator_df,
        x='Year',
        y=indicator,
        markers=True,
        title=f"{indicator} Over Time"
    )
    fig_indicator.update_traces(line_color='steelblue')
    fig_indicator.update_layout(height=400)
    st.plotly_chart(fig_indicator, use_container_width=True)

# ---- ROW 4: CORRELATION ----
st.subheader("Visitor Correlation with Indicators")
