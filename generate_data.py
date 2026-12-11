"""Generates a synthetic customer dataset (customers.csv). Run: python generate_data.py"""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)

# (share, age, income k/yr, spending score, purchases/yr, avg order value Rs, days since last purchase)
GROUPS = [
    (0.22, (26, 4),  (55, 10),  (80, 8),  (34, 5),  (1800, 300),  (12, 6)),
    (0.18, (40, 6),  (110, 14), (80, 8),  (30, 5),  (5200, 700),  (15, 7)),
    (0.22, (36, 10), (35, 8),   (25, 8),  (8, 3),   (700, 200),   (70, 25)),
    (0.14, (46, 7),  (105, 15), (22, 8),  (6, 2),   (2600, 500),  (85, 30)),
    (0.24, (38, 9),  (62, 9),   (50, 7),  (17, 4),  (1700, 350),  (35, 12)),
]
rows = []
for share, age, inc, spend, freq, aov, rec in GROUPS:
    n = int(500 * share)
    rows.append(pd.DataFrame({
        "age": rng.normal(*age, n).clip(18, 70).round(),
        "annual_income_k": rng.normal(*inc, n).clip(12, 160).round(1),
        "spending_score": rng.normal(*spend, n).clip(1, 100).round(),
        "purchase_frequency": rng.normal(*freq, n).clip(1, 60).round(),
        "avg_order_value": rng.normal(*aov, n).clip(200, 9000).round(),
        "days_since_last_purchase": rng.normal(*rec, n).clip(1, 180).round(),
    }))
df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "customer_id", [f"CUST{1001+i}" for i in range(len(df))])
df.insert(2, "gender", rng.choice(["Male", "Female"], len(df)))
df.to_csv("customers.csv", index=False)
print(f"Wrote {len(df)} customers")
