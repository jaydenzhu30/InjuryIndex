import pandas as pd

DATA_PATH = "data/raw/PlayerStatistics.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)
print("Rows, columns:", df.shape)
print(df.dtypes)

dates = pd.to_datetime(df["gameDateTimeEst"])
print("First game:", dates.min())
print("Last game:", dates.max())
print("Unique People:", df["personId"].nunique())
print("First and Last Names:",(df["firstName"] + " " + df["lastName"]).nunique())
print("Blank:", df.isna().sum())