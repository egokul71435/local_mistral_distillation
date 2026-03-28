import lmstudio as lms
from datasets import load_dataset
import pandas as pd
import re
import csv

# load dataset

# ds = load_dataset("xw27/scibench")
# ds["train"].to_csv("scibench.csv", index=False)

df = pd.read_csv("scibench.csv")
df['predicted_answer'] = None
df['is_correct'] = None

# eval on first 25, compare to ground truth

for index, row in df[:25].iterrows():

    question = row['problem_text']
    true_answer = row['answer_number']
    prompt = f"Solve the problem: {question} step by step using plain text and simple arithmetic. Do not use LaTeX, markdown, or formatting. Write your final answer on a new line as: #### <number>"

    with lms.Client() as client:
        model = client.llm.model()
        result = model.respond(prompt)
        clean_content = result.content.replace('\n', ' ').replace('\r', '')
        df.at[index, 'predicted_answer'] = clean_content

        if '####' in clean_content:
            after = clean_content.split('####')[-1].strip()
            match = re.search(r'-?\d+\.?\d*', after)
            answer = float(match.group()) if match else None
            df.at[index, 'is_correct'] = answer == float(true_answer)

        else:
            df.at[index, 'is_correct'] = False

df.to_csv("scibench_results.csv", index=False)







# with lms.Client() as client:
#     model = client.llm.model()
#     result = model.respond(prompt)
#     print(result.content)

#     if "####" in result.content:
#         after = result.content.split("####")[-1].strip()
#         # Extract the first number (handles units, extra text, etc.)
#         match = re.search(r'-?\d+\.?\d*', after)
#         answer = float(match.group()) if match else None
#         print(f"Extracted answer: {answer}")
#         print(f"Match expected: {answer == float(expected_answer)}")


# print(f"Expected answer: {expected_answer}")


# # get first question from train.csv
# question = pd.read_csv("scibench.csv")["problem_text"][0]
# prompt = f"Think step by step and answer: {question}"

# with lms.Client() as client:
#     model = client.llm.model()
#     result = model.respond(prompt)
#     print(result.content)





