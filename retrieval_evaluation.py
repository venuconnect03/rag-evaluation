import os
import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import context_precision, context_recall

# 1. Load environment variables
load_dotenv()

# 2. Load documents
loader = DirectoryLoader(
    "documents/",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

print(f"Documents loaded: {len(documents)}")

# 3. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print(f"documents chunks created: {len(chunks)}")

# 4. Generate embeddings
embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

# 5. Create FAISS vector store
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

print(f"FAISS vector store created successfully.")

# 6. Load evaluation dataset
df = pd.read_csv(
    "data/evaluation_dataset.csv"
)

# 7. Retrieve relevant documents
questions = df["question"].tolist()
contexts = []

for question in questions:
    retrieved_docs = retriever.invoke(question)

    retrieved_text = [
        doc.page_content for doc in retrieved_docs
    ]

    contexts.append(retrieved_text)

print("Relevant documents retrieved.")

# 8. Prepare RAGAS dataset
dataset = Dataset.from_dict({
    "question": questions,
    "contexts": contexts,
    "reference": df["ground_truth"].tolist(),
    "reference_contexts": [
        [context] for context in df["ground_truth_context"].tolist()
    ]
})

# 9. Configure Gemini for RAGAS
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in the .env file.")

gemini = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0,
    max_retries=2,
    timeout=120
)

evaluator_llm = LangchainLLMWrapper(gemini)

# 10. Configure Ragas evaluation
run_config = RunConfig(
    timeout=300,
    max_workers=2
)

# 11. Evaluate retrieval quality
results = evaluate(
    dataset=dataset,
    metrics=[
        context_precision,
        context_recall
    ],
    llm=evaluator_llm,
    run_config=run_config,
    raise_exceptions=True,
)

# 12. Display evaluation results
results_df = results.to_pandas()

print("\nRetrieval Evaluation Results:")
print(results_df[["context_precision", "context_recall"]].mean())

results_df.to_csv(
    "data/retrieval_evaluation_results.csv",
    index=False
)

print("\nResults saved to data/retrieval_evaluation_results.csv")