import os
import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq

from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import faithfulness, answer_correctness


# 1. Load environment variables
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in the .env file.")

# 2. Load documents
loader = DirectoryLoader(
    "documents/",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

if not documents:
    raise ValueError("No text documents found in the documents/ directory.")

print(f"Documents loaded: {len(documents)}")


# 3. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print(f"Document chunks created: {len(chunks)}")


# 4. Generate embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 5. Create FAISS vector store
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

print("FAISS vector store created successfully.")


# 6. Load evaluation dataset
df = pd.read_csv("data/evaluation_dataset.csv")

required_columns = {
    "question",
    "ground_truth",
    "ground_truth_context"
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns in evaluation_dataset.csv: {missing_columns}"
    )

df = df.dropna(
    subset=["question", "ground_truth", "ground_truth_context"]
).reset_index(drop=True)

if df.empty:
    raise ValueError("The evaluation dataset contains no valid rows.")

questions = df["question"].astype(str).tolist()
references = df["ground_truth"].astype(str).tolist()

print(f"Evaluation questions: {len(questions)}")

# 7. Configure Groq for answer generation and Ollama for evaluation
generation_llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    groq_api_key=groq_api_key,
    temperature=0,
    max_retries=2,
    timeout=120
)

evaluation_llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
)

# 8. Retrieve relevant documents and generate answers using Groq
answers = []
retrieved_contexts = []

for index, question in enumerate(questions, start=1):

    print(f"Processing question {index}/{len(questions)}")

    retrieved_docs = retriever.invoke(question)

    context = [
        doc.page_content
        for doc in retrieved_docs
    ]

    retrieved_contexts.append(context)

    context_text = "\n\n".join(context)

    prompt = f"""
You are a helpful company knowledge assistant.

Answer the question using only the provided context.
If the context does not contain enough information,
clearly state that the information is not available.

Do not invent facts.

Context:
{context_text}

Question:
{question}

Answer:
"""

    response = generation_llm.invoke(prompt)

    answer = response.content

    answers.append(answer.strip())


print("Answers generated successfully.")


# 9. Prepare the RAGAS evaluation dataset
dataset = Dataset.from_dict({
    "user_input": questions,
    "response": answers,
    "retrieved_contexts": retrieved_contexts,
    "reference": references
})


# 10. Configure Ollama LLM and HuggingFace embeddings for RAGAS evaluation
evaluator_llm = LangchainLLMWrapper(evaluation_llm)

evaluator_embeddings = LangchainEmbeddingsWrapper(embeddings)

faithfulness.timeout = 300
answer_correctness.timeout = 300

run_config = RunConfig(
    timeout=300,
    max_workers=4
)


# 11. Evaluate answer quality
results = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_correctness
    ],
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
    run_config=run_config,
    raise_exceptions=True
)

# 12. Display evaluation results
results_df = results.to_pandas()

print("\nAnswer Evaluation Results:")

print(
    results_df[
        ["faithfulness", "answer_correctness"]
    ].mean()
)


# 13. Save evaluation results
output_path = "data/answer_evaluation_results.csv"

results_df.to_csv(
    output_path,
    index=False
)

print(f"\nResults saved to {output_path}")