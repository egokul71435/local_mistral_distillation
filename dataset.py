from datasets import load_dataset

ds = load_dataset("xw27/scibench")

# save to csv

ds["train"].to_csv("scibench.csv", index=False)