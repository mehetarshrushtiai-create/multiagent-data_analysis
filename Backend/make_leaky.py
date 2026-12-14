import pandas as pd

df = pd.read_csv("data/titanic.csv")
df["outcome_flag"] = df["Survived"]   # a column that gives away the answer
df.to_csv("data/titanic_leaky.csv", index=False)
print("Created data/titanic_leaky.csv")