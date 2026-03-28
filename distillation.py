import pandas as pd


# load scibench_results.csv and print accuracy of first 25 rows

df = pd.read_csv("scibench_results.csv")
accuracy = df['is_correct'].head(25).mean()
print(f"Accuracy of first 25 rows: {accuracy}")

print(df.head(25)[['is_correct']])