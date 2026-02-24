import pandas as pd

df = pd.read_csv("logs/predictions.csv")

print("Total Predictions:", len(df))

positive_rate = df["prediction"].mean()
print("Positive Sentiment Rate:", positive_rate)
