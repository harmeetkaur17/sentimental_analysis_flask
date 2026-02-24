
import pandas as pd
import joblib
from train_model import train_and_save

# load new production data (reviews and predictions)
df = pd.read_csv("logs/predictions.csv")

# only retrain if we have enough new data
if len(df) > 10:
    print("Retraining model...")
    train_and_save()
    print("Model updated!")
else:
    print("Not enough new data.")
