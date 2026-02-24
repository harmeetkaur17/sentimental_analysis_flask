from datasets import load_dataset
import pandas as pd

# load IMDb dataset - this is the training data that model knows
ds = load_dataset("imdb")

# convert training split to dataframe
train = pd.DataFrame(ds["train"])

# read predictions file (headers already exist) - from production - new reviews
new = pd.read_csv("logs/predictions.csv")

print("DATA SUMMARY")
print("----------------")
print("Training samples:", len(train))
print("New reviews:", len(new))

# use subset for speed
train_sample = train.sample(5000, random_state=42)

# vocabulary from training data
train_words = set(" ".join(train_sample["text"]).lower().split())

# vocabulary from new reviews
new_words = set(" ".join(new["text"]).lower().split())

# detect unseen words
new_vocab = new_words - train_words

print("\nNew Words Detected:")
print(new_vocab)

# simple drift rule
if len(new_vocab) > 10:
    print("\nLanguage drift likely detected!")
else:
    print("\nNo significant drift")