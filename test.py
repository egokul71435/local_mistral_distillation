import lmstudio as lms
import pandas as pd

# Option A: Default connection (Recommended)
# This automatically looks for LM Studio on localhost:1234
# get first question from train.csv
question = pd.read_csv("scibench.csv")["problem_text"][0]
prompt = f"Think step by step and answer: {question}"

with lms.Client() as client:
    model = client.llm.model()
    result = model.respond(prompt)
    print(result.content)

