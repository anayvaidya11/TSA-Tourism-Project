report = """
================================================================================
TSA DATA SCIENCE AND ANALYTICS — PROJECT SUMMARY REPORT
Research Question: What socioeconomic and environmental factors best predict 
monthly visitation to U.S. National Parks, and can we forecast future visitation 
to identify parks at risk of overtourism or undervisitation?
================================================================================

DATASETS USED
--------------------------------------------------------------------------------
1. NPS Visitation Data (irma.nps.gov)
   - 7,825 rows | 398 parks | 2004-2024
   - Key variable: Annual Recreation Visitors per park

2. EIA Gasoline Prices (eia.gov)
   - Monthly US average retail gas prices 1990-2024
   - Aggregated to annual averages
   - Key variable: AvgGasPrice (dollars per gallon)

3. NOAA Climate Data (ncei.noaa.gov)
   - Monthly temperature and precipitation for 4 US regions
   - Northeast, Southeast, Southwest, Northwest
   - Key variables: AvgTemp (°F), AvgPrecip (inches)

4. BLS Unemployment Rate (bls.gov)
   - Monthly national unemployment rate 1993-2024
   - Aggregated to annual averages
   - Key variable: AvgUnemployment (%)

5. Google Trends (via pytrends API)
   - Monthly search interest scores for 10 major national parks
   - 2004-2024
   - Key variable: AvgTrendsScore (0-100)

MASTER DATASET
--------------------------------------------------------------------------------
- 210 rows (10 parks x 21 years)
- 8 columns: ParkName, Year, RecreationVisitors, AvgGasPrice,
  AvgUnemployment, AvgTemp, AvgPrecip, AvgTrendsScore
- Parks analyzed: Acadia, Cuyahoga Valley, Grand Canyon, Grand Teton,
  Joshua Tree, Olympic, Rocky Mountain, Yellowstone, Yosemite, Zion

METHODS
--------------------------------------------------------------------------------
1. Data Collection: Downloaded from 5 public sources + programmatic 
   Google Trends API pull via Python pytrends library

2. Data Cleaning: pandas — removed junk rows, standardized column names,
   converted data types, aggregated monthly to annual, merged on Year/ParkName

3. Exploratory Analysis: Correlation matrix to identify predictor strength

4. Modeling: 
   - Linear Regression (baseline)
   - Random Forest Regressor (100 trees, random_state=42)
   - Validation: Leave-One-Year-Out Cross Validation (21 folds)
   - Scaling: StandardScaler applied to all features

5. Forecasting: 2025-2027 projections using compound annual adjustments:
   - Gas prices: +2% per year
   - Unemployment: -2% per year (gradual improvement)
   - Temperature: +0.1°F per year (climate trend)
   - Google Trends: +5% per year (social media growth)

RESULTS
--------------------------------------------------------------------------------
CORRELATION MATRIX (see correlation_matrix.png):
   - AvgUnemployment vs RecreationVisitors: -0.30 (strongest predictor)
     Higher unemployment = fewer park visits
   - AvgTrendsScore vs RecreationVisitors: +0.28
     More Google searches = more visitors
   - AvgPrecip vs RecreationVisitors: +0.27
     Wetter years slightly correlate with more visits
   - AvgTemp vs RecreationVisitors: +0.23
     Warmer years slightly more visits
   - AvgGasPrice vs RecreationVisitors: +0.04
     Surprisingly weak at annual level
   - AvgTemp and AvgPrecip correlate at 0.66 with each other
     (multicollinearity — measuring similar climate signal)

MODEL PERFORMANCE (see r2_by_year.png):
   - Linear Regression: Mean R² = -0.191, MAE = 700,182 visitors
     (negative R² confirms non-linear relationships)
   - Random Forest: Mean R² = 0.335, MAE = 488,623 visitors
     (explains 33.5% of variance in annual visitation)
   - Model performs well in stable years (R² 0.6-0.95)
   - Crashes in 2020 due to COVID — an unprecedented external shock
     the model could not predict from socioeconomic variables alone

FEATURE IMPORTANCE (see feature_importance.png):
   1. ParkEncoded (Park Identity): 41.7%
      Each park has its own baseline visitor level
   2. AvgTrendsScore (Google Trends): 29.9%
      Online search interest is the strongest external predictor
   3. AvgUnemployment: 10.9%
      Economic conditions significantly affect discretionary travel
   4. AvgTemp: 7.7%
   5. AvgGasPrice: 5.5%
   6. AvgPrecip: 4.2%

ACTUAL VS PREDICTED (see actual_vs_predicted.png):
   - Points cluster tightly around the perfect prediction line
   - Model captures the full visitor range from 1.2M to 6.4M
   - Some scatter at higher visitor counts (Yellowstone, Grand Canyon)

2025-2027 FORECAST (see forecast_2027.png, park_trends.png):

   OVERTOURISM RISK (approaching/exceeding historical peak):
   - Joshua Tree NP: 99.5% of peak in 2025, 102.7% by 2026
     ACTION NEEDED: Visitor caps, timed entry reservations
   - Acadia NP: 95.4% of peak in 2025
     ACTION NEEDED: Monitor closely, prepare crowd management

   UNDERVISITATION RISK (declining below 80% of peak):
   - Grand Canyon NP: 74.3% in 2025, declining to 66.4% by 2027
     ACTION NEEDED: Tourism marketing campaigns, accessibility improvements

   STABLE (80-95% of historical peak):
   - Zion, Yellowstone, Olympic, Grand Teton, Cuyahoga Valley: 88-93%
   - Rocky Mountain, Yosemite: slowly drifting toward undervisitation threshold

CONCLUSIONS
--------------------------------------------------------------------------------
1. Park identity and online search interest (Google Trends) are the dominant 
   predictors of national park visitation, together accounting for 72% of 
   feature importance in the Random Forest model.

2. Unemployment is the strongest purely socioeconomic predictor (-0.30 
   correlation), confirming that economic downturns directly suppress 
   discretionary tourism.

3. Gas prices have surprisingly little effect at the annual level, suggesting 
   visitors plan around seasonal factors more than fuel costs.

4. COVID-19 (2020) represents a structural break that no model trained on 
   normal conditions could predict — underscoring the importance of 
   scenario planning for black swan events in tourism forecasting.

5. Joshua Tree and Acadia face genuine overtourism risk by 2026-2027 and 
   should be prioritized for visitor management interventions.

6. Grand Canyon faces a concerning post-COVID recovery gap and needs 
   targeted marketing investment to restore visitation to historical levels.

NEXT STEPS
--------------------------------------------------------------------------------
1. Expand to all 400+ NPS parks using park-specific Google Trends data
2. Incorporate monthly granularity for seasonal overtourism detection
3. Add carrying capacity data (max sustainable visitors per park) for 
   more precise overtourism thresholds
4. Model economic impact of undervisitation on gateway communities
5. Test intervention scenarios: what happens to Joshua Tree if a 
   visitor cap of 3M is implemented?
6. Incorporate social media sentiment (not just volume) as a predictor

CHARTS PRODUCED
--------------------------------------------------------------------------------
1. correlation_matrix.png   — Heatmap of all predictor correlations
2. feature_importance.png   — Random Forest feature importance ranking
3. actual_vs_predicted.png  — Scatter plot of model accuracy
4. r2_by_year.png           — Model performance across all 21 years
5. forecast_2027.png        — 2027 risk classification by park
6. park_trends.png          — Historical + forecasted trends per park

================================================================================
END OF REPORT
================================================================================
"""

with open('../outputs/project_summary_report.txt', 'w') as f:
    f.write(report)

print(report)
print("Saved to outputs/project_summary_report.txt")
