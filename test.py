import lmstudio as lms
import pandas as pd
import re

# Option A: Default connection (Recommended)
# This automatically looks for LM Studio on localhost:1234
# get first question from train.csv
question = pd.read_csv("scibench.csv")["problem_text"][0]
expected_answer = pd.read_csv("scibench.csv")["answer_number"][0]

prompt = f"Solve the problem: {question} step by step using plain text and simple arithmetic. Do not use LaTeX, markdown, or formatting. Write your final answer on a new line as: #### <number>"

with lms.Client() as client:
    model = client.llm.model()
    result = model.respond(prompt)
    print(result.content)

    if "####" in result.content:
        after = result.content.split("####")[-1].strip()
        # Extract the first number (handles units, extra text, etc.)
        match = re.search(r'-?\d+\.?\d*', after)
        answer = float(match.group()) if match else None
        print(f"Extracted answer: {answer}")
        print(f"Match expected: {answer == float(expected_answer)}")

print(f"Expected answer: {expected_answer}")
