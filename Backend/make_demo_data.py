import os

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600

area = rng.normal(1600, 450, n).clip(500, 4000).round()
bedrooms = np.clip((area / 600 + rng.normal(0, 0.7, n)).round(), 1, 6).astype(int)
bathrooms = np.clip((bedrooms * 0.6 + rng.normal(0, 0.5, n)).round(), 1, 5).astype(int)
age = rng.integers(0, 60, n).astype(float)
neighborhood = rng.choice(["Downtown", "Suburb", "Rural"], n, p=[0.3, 0.5, 0.2])
garage = rng.integers(0, 2, n)

neighborhood_bonus = {"Downtown": 90000, "Suburb": 40000, "Rural": 0}
price = (
    50000
    + area * 110
    + bedrooms * 7000
    + bathrooms * 9000
    - age * 600
    + garage * 12000
    + np.array([neighborhood_bonus[x] for x in neighborhood])
    + rng.normal(0, 18000, n)
).round(-2)

df = pd.DataFrame({
    "listing_id": range(1001, 1001 + n),
    "area_sqft": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age,
    "neighborhood": neighborhood,
    "has_garage": garage,
    "price": price,
})

# a few missing values, so the cleaner has something to do
df.loc[rng.choice(n, 30, replace=False), "age_years"] = np.nan

os.makedirs("data", exist_ok=True)
df.to_csv("data/housing_demo.csv", index=False)
print("Created data/housing_demo.csv with", len(df), "rows")