# RAG Evaluation

A beginner-friendly Retrieval-Augmented Generation (RAG) evaluation project built using Python, LangChain, FAISS, Hugging Face embeddings, Google Gemini, and RAGAS.

This project evaluates retrieval quality and generated answer quality using four evaluation metrics.

## Features

- Load documents from text files.
- Split documents into smaller chunks.
- Generate embeddings using Hugging Face.
- Store and retrieve document chunks using FAISS.
- Evaluate retrieval quality using RAGAS.
- Generate answers using Google Gemini.
- Evaluate answer quality using RAGAS.
- Save evaluation results as CSV files.
- Combine retrieval and answer evaluation results into a single report.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| LangChain | Document loading, text splitting, and retrieval |
| Hugging Face | Generate text embeddings |
| FAISS | Vector storage and similarity search |
| Google Gemini | Answer generation and LLM-based evaluation |
| RAGAS | Evaluate retrieval and answer quality |
| Pandas | Process evaluation datasets and results |
| Hugging Face Datasets | Prepare datasets for evaluation |
| python-dotenv | Load environment variables |

## Project Structure

```text
rag-evaluation/
├── documents/
│   ├── company_policy.txt
│   └── it_hr_faq.txt
├── data/
│   ├── evaluation_dataset.csv
│   ├── retrieval_evaluation_results.csv
│   ├── answer_evaluation_results.csv
│   └── combined_evaluation_results.csv
├── retrieval_evaluation.py
├── answer_evaluation.py
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Evaluation Metrics

This project evaluates RAG performance using four metrics.

| Metric | Description |
|---|---|
| Context Precision | Measures whether relevant retrieved chunks are ranked ahead of irrelevant chunks. |
| Context Recall | Measures how much relevant reference information is retrieved. |
| Faithfulness | Measures whether the generated answer is supported by the retrieved context. |
| Answer Correctness | Evaluates the generated answer against the reference answer. |

RAGAS scores these metrics on a scale from 0 to 1. Higher scores generally indicate better performance.

## How It Works

1. Load documents from the `documents/` directory.
2. Split documents into chunks.
3. Generate embeddings using Hugging Face.
4. Store embeddings in a FAISS vector store.
5. Retrieve relevant document chunks for each question.
6. Evaluate retrieval quality using Context Precision and Context Recall.
7. Generate answers using Google Gemini.
8. Evaluate answer quality using Faithfulness and Answer Correctness.
9. Combine the evaluation results and save them as CSV files.

## Configuration

| Parameter | Value |
|---|---|
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS |
| Chunk Size | 500 characters |
| Chunk Overlap | 50 characters |
| Retrieved Chunks (`k`) | 4 |
| LLM | `gemini-3.5-flash-lite` |
| Temperature | 0 |

## Requirements

- Python installed
- Google Gemini API key
- Internet connection for API calls and initial model downloads
- Required Python packages listed in `requirements.txt`

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/venuconnect03/rag-evaluation.git
cd rag-evaluation
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API Key

Create a `.env` file in the project root directory.

Add your API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Replace the placeholder with your actual API key.

**Important:** Never upload your `.env` file or expose your API key on GitHub.

### 5. Prepare the Evaluation Dataset

Place your evaluation dataset at:

`data/evaluation_dataset.csv`

The CSV file must contain these columns:

| Column | Description |
|---|---|
| `question` | Evaluation question |
| `ground_truth` | Reference answer |
| `ground_truth_context` | Reference context containing the relevant information |

## Running the Project

### 1. Retrieval Evaluation

Run:

```bash
python retrieval_evaluation.py
```

Evaluates:
- Context Precision
- Context Recall

Output:

`data/retrieval_evaluation_results.csv`

### 2. Answer Evaluation

Run:

```bash
python answer_evaluation.py
```

Generates answers using Gemini and evaluates:
- Faithfulness
- Answer Correctness

Output:

`data/answer_evaluation_results.csv`

### 3. Complete Evaluation Pipeline

Run:

```bash
python main.py
```

This program runs both evaluation programs, combines their results, and calculates the average scores for all four metrics.

Output:

`data/combined_evaluation_results.csv`

**Note:** Running `main.py` executes both evaluations again and makes additional Gemini API calls.

## Understanding the Results

The evaluation results help identify potential weaknesses in a RAG system.

- **High Context Precision:** Retrieved chunks are generally relevant.
- **High Context Recall:** Much of the relevant reference information is retrieved.
- **High Faithfulness:** Generated answers are generally supported by the retrieved context.
- **High Answer Correctness:** Generated answers generally match the reference answers.

Evaluation scores depend on the dataset, reference quality, and evaluator behavior. High scores do not guarantee production readiness.

## Limitations

- Evaluation quality depends on the accuracy of reference answers and contexts.
- LLM-based evaluation can introduce evaluator bias.
- Small datasets may not represent real-world performance.
- Gemini API calls may consume API quota.
- High evaluation scores do not guarantee that every answer is correct.

## Future Improvements

- Experiment with different chunk sizes and overlap settings.
- Compare different embedding models.
- Test different retrieval values for `k`.
- Compare vector search with hybrid search.
- Expand the evaluation dataset.
- Track evaluation scores across experiments.
- Add logging, automated tests, and retrieval latency measurements.

## Learning Outcomes

Through this project, I learned how to:

- Build a document retrieval pipeline.
- Generate embeddings and perform vector search.
- Prepare datasets for RAG evaluation.
- Evaluate retrieval quality using RAGAS.
- Evaluate answer faithfulness and correctness.
- Integrate Google Gemini with LangChain.
- Automate evaluation workflows using Python.
- Save and analyze evaluation results using Pandas.

## Author

**VENU.L**

GitHub: https://github.com/venuconnect03
