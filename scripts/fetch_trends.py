from pytrends.request import TrendReq
import pandas as pd
import time

pytrends = TrendReq(hl='en-US', tz=360)

# Top 10 most visited national parks
parks = [
    "Yellowstone National Park",
    "Grand Canyon National Park",
    "Zion National Park",
    "Rocky Mountain National Park",
    "Yosemite National Park",
    "Acadia National Park",
    "Olympic National Park",
    "Grand Teton National Park",
    "Cuyahoga Valley National Park",
    "Joshua Tree National Park"
]

all_trends = []

for park in parks:
    print(f"Fetching trends for {park}...")
    pytrends.build_payload([park], timeframe='2004-01-01 2024-12-31', geo='US')
    data = pytrends.interest_over_time()
    if not data.empty:
        data = data.drop(columns=['isPartial'])
        data.columns = ['trends_score']
        data['park'] = park
        all_trends.append(data)
    time.sleep(10)  # be polite to Google's API

df = pd.concat(all_trends)
df.to_csv('../data/google_trends.csv')
print("Done! Saved to data/google_trends.csv")