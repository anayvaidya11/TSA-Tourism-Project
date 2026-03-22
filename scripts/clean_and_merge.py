import pandas as pd
import numpy as np

# ---- 1. LOAD AND CLEAN NPS VISITATION DATA ----
print("Loading NPS visitation data...")
nps = pd.read_csv('../data/nps_visitation.csv', skiprows=3)
nps = nps[['ParkName', 'Year', 'RecreationVisitors']]
nps = nps[nps['Year'].str.match(r'^\d{4}$', na=False)]
nps['Year'] = nps['Year'].astype(int)
nps['RecreationVisitors'] = pd.to_numeric(
    nps['RecreationVisitors'].astype(str).str.replace(',', ''),
    errors='coerce'
)
nps = nps.dropna()
nps = nps[(nps['Year'] >= 2004) & (nps['Year'] <= 2024)]
print(
    f"NPS data: {len(nps)} rows, {nps['Year'].nunique()} years, {nps['ParkName'].nunique()} parks")

# ---- 2. LOAD AND CLEAN GAS PRICES ----
print("\nLoading gas prices...")
gas = pd.read_excel('../data/gas_prices.xls', sheet_name='Data 1', skiprows=2)
gas.columns = ['Date', 'GasPrice']
gas['Date'] = pd.to_datetime(gas['Date'])
gas['Year'] = gas['Date'].dt.year
gas = gas.dropna(subset=['GasPrice'])
gas = gas.groupby('Year')['GasPrice'].mean().reset_index()
gas.columns = ['Year', 'AvgGasPrice']
gas = gas[(gas['Year'] >= 2004) & (gas['Year'] <= 2024)]
print(f"Gas prices: {len(gas)} rows")

# ---- 3. LOAD AND CLEAN UNEMPLOYMENT ----
print("\nLoading unemployment data...")
unemp = pd.read_excel('../data/unemployment.xlsx', skiprows=10)
unemp.columns = ['Year', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
unemp = unemp[unemp['Year'] != 'Year']
unemp['Year'] = pd.to_numeric(unemp['Year'], errors='coerce')
unemp = unemp.dropna(subset=['Year'])
unemp['Year'] = unemp['Year'].astype(int)
unemp['AvgUnemployment'] = unemp[['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']].mean(axis=1)
unemp = unemp[['Year', 'AvgUnemployment']]
unemp = unemp[(unemp['Year'] >= 2004) & (unemp['Year'] <= 2024)]
print(f"Unemployment: {len(unemp)} rows")

# ---- 4. LOAD AND CLEAN CLIMATE DATA ----
print("\nLoading climate data...")
regions = ['northeast', 'southeast', 'southwest', 'northwest']
temp_dfs = []
precip_dfs = []

for region in regions:
    t = pd.read_csv(f'../data/temp_{region}.csv', skiprows=4)
    t.columns = ['Date', 'Temp']
    t['Date'] = pd.to_datetime(t['Date'], format='%Y%m')
    t['Year'] = t['Date'].dt.year
    t['Region'] = region
    temp_dfs.append(t)

    p = pd.read_csv(f'../data/precip_{region}.csv', skiprows=4)
    p.columns = ['Date', 'Precip']
    p['Date'] = pd.to_datetime(p['Date'], format='%Y%m')
    p['Year'] = p['Date'].dt.year
    p['Region'] = region
    precip_dfs.append(p)

all_temps = pd.concat(temp_dfs)
all_precips = pd.concat(precip_dfs)
avg_temp = all_temps.groupby('Year')['Temp'].mean().reset_index()
avg_temp.columns = ['Year', 'AvgTemp']
avg_precip = all_precips.groupby('Year')['Precip'].mean().reset_index()
avg_precip.columns = ['Year', 'AvgPrecip']
avg_temp = avg_temp[(avg_temp['Year'] >= 2004) & (avg_temp['Year'] <= 2024)]
avg_precip = avg_precip[(avg_precip['Year'] >= 2004) &
                        (avg_precip['Year'] <= 2024)]
print(
    f"Temperature: {len(avg_temp)} rows, Precipitation: {len(avg_precip)} rows")

# ---- 5. LOAD AND CLEAN GOOGLE TRENDS ----
print("\nLoading Google Trends data...")
trends = pd.read_csv('../data/google_trends.csv')
print(trends.head())
print(trends.columns.tolist())
# ---- 5 CONT. CLEAN GOOGLE TRENDS ----
trends['date'] = pd.to_datetime(trends['date'])
trends['Year'] = trends['date'].dt.year
trends = trends.groupby(['park', 'Year'])['trends_score'].mean().reset_index()
trends.columns = ['ParkName', 'Year', 'AvgTrendsScore']
trends = trends[(trends['Year'] >= 2004) & (trends['Year'] <= 2024)]
print(f"Google Trends: {len(trends)} rows")
# ---- FIX PARK NAME MAPPING ----
park_name_map = {
    'Acadia National Park': 'Acadia NP',
    'Cuyahoga Valley National Park': 'Cuyahoga Valley NP',
    'Grand Canyon National Park': 'Grand Canyon NP',
    'Grand Teton National Park': 'Grand Teton NP',
    'Joshua Tree National Park': 'Joshua Tree NP',
    'Olympic National Park': 'Olympic NP',
    'Rocky Mountain National Park': 'Rocky Mountain NP',
    'Yellowstone National Park': 'Yellowstone NP',
    'Yosemite National Park': 'Yosemite NP',
    'Zion National Park': 'Zion NP'
}
trends['ParkName'] = trends['ParkName'].map(park_name_map)
trends = trends.dropna(subset=['ParkName'])
print("NPS park names sample:")
print(nps['ParkName'].unique()[:10])
print("\nTrends park names:")
print(trends['ParkName'].unique())

# ---- 6. MERGE EVERYTHING ----
print("\nMerging all datasets...")

# Start with NPS as base
master = nps.copy()

# Merge socioeconomic and climate data (year-level)
master = master.merge(gas, on='Year', how='left')
master = master.merge(unemp, on='Year', how='left')
master = master.merge(avg_temp, on='Year', how='left')
master = master.merge(avg_precip, on='Year', how='left')

# Merge Google Trends (park + year level)
master = master.merge(trends, on=['ParkName', 'Year'], how='left')

# Drop any remaining nulls
master = master.dropna()

print(f"\nMASTER DATASET: {len(master)} rows, {master.columns.tolist()}")
print(master.head())

# Save to CSV
master.to_csv('../data/master_dataset.csv', index=False)
print("\nSaved master_dataset.csv!")
