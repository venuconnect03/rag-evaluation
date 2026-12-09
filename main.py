import subprocess
import sys
from pathlib import Path

import pandas as pd


# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

retrieval_file = DATA_DIR / "retrieval_evaluation_results.csv"
answer_file = DATA_DIR / "answer_evaluation_results.csv"
combined_file = DATA_DIR / "combined_evaluation_results.csv"


# 2. Run retrieval evaluation
print("\nStarting retrieval evaluation...\n")

subprocess.run(
    [sys.executable, str(BASE_DIR / "retrieval_evaluation.py")],
    cwd=BASE_DIR,
    check=True
)

print("\nRetrieval evaluation completed.")


# 3. Run answer evaluation
print("\nStarting answer evaluation...\n")

subprocess.run(
    [sys.executable, str(BASE_DIR / "answer_evaluation.py")],
    cwd=BASE_DIR,
    check=True
)

print("\nAnswer evaluation completed.")


# 4. Check whether result files exist
if not retrieval_file.exists():
    raise FileNotFoundError(
        f"Retrieval results not found: {retrieval_file}"
    )

if not answer_file.exists():
    raise FileNotFoundError(
        f"Answer results not found: {answer_file}"
    )


# 5. Load evaluation results
retrieval_df = pd.read_csv(retrieval_file)
answer_df = pd.read_csv(answer_file)


# 6. Standardize the question column names
if "user_input" not in retrieval_df.columns:
    raise ValueError(
        "The retrieval results must contain a 'user_input' column."
    )

if "user_input" not in answer_df.columns:
    raise ValueError(
        "The answer results must contain a 'user_input' column."
    )

retrieval_df = retrieval_df.rename(
    columns={"user_input": "question"}
)

answer_df = answer_df.rename(
    columns={"user_input": "question"}
)

# 7. Select the evaluation metrics
retrieval_columns = [
    "question",
    "context_precision",
    "context_recall"
]

answer_columns = [
    "question",
    "faithfulness",
    "answer_correctness"
]

for column in retrieval_columns:
    if column not in retrieval_df.columns:
        raise ValueError(
            f"Missing column in retrieval results: {column}"
        )

for column in answer_columns:
    if column not in answer_df.columns:
        raise ValueError(
            f"Missing column in answer results: {column}"
        )


retrieval_df = retrieval_df[retrieval_columns]
answer_df = answer_df[answer_columns]


# 8. Combine both evaluation results
combined_df = pd.merge(
    retrieval_df,
    answer_df,
    on="question",
    how="inner",
    validate="one_to_one"
)


# 9. Check the combined results
if combined_df.empty:
    raise ValueError(
        "No matching questions were found in the two result files."
    )

if len(combined_df) != len(retrieval_df) or len(combined_df) != len(answer_df):
    raise ValueError(
        "The evaluation files contain unmatched questions. "
        "Check that both programs use the same evaluation dataset."
    )


# 10. Display average evaluation scores
metric_columns = [
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_correctness"
]

print("\nCombined Evaluation Results:")
print(combined_df[metric_columns].mean())


# 11. Save combined results
combined_df.to_csv(
    combined_file,
    index=False
)

print(f"\nCombined results saved to: {combined_file}")
print(f"Total questions evaluated: {len(combined_df)}")