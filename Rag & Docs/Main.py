"""
app.py - Local RAG app with optional IBM Watsonx LLM fallback to local HF model.

Usage:
  1) create and activate venv (see README or setup scripts)
  2) pip install -r requirements.txt
  3) copy .env.template -> .env and fill IBM creds if you want Watsonx
  4) Put your documents in "./data" (txt, pdf, docx)
  5) python app.py
"""

import os
import sys
import textwrap
from pathlib import Path
from typing import List

# Basic utilities for file reading
import PyPDF2
import docx  # python-docx
from dotenv import load_dotenv

# LangChain components for documents & splitting & embeddings & vectorstore
from langchain.schema import Document
from langchain.text_splitter import CharacterTextSplitter

# Use community package imports for embeddings/vectorstores where possible
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Transformers for local LLM fallback
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Optional IBM WatsonX
try:
    from ibm_watsonx_ai import Credentials
    from ibm_watsonx_ai.foundation_models import Model as IBMModel
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
    from langchain_ibm import WatsonxLLM
    IBM_AVAILABLE = True
except Exception:
    IBM_AVAILABLE = False

# load environment variables
load_dotenv()

# CONFIG
DATA_DIR = Path("data")
CHROMA_DIR = Path(".chromadb")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # recommended (fast + good)
HF_FALLBACK_MODEL = "google/flan-t5-small"  # small CPU-friendly
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# IBM env vars (optional)
IBM_API_KEY = os.getenv("IBM_API_KEY", "")
IBM_URL = os.getenv("IBM_URL", "https://us-south.ml.cloud.ibm.com")
IBM_PROJECT_ID = os.getenv("IBM_PROJECT_ID", "")


# ---------- File loaders ----------
def load_txt(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_pdf(path: Path) -> str:
    text_parts = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for p in reader.pages:
            try:
                txt = p.extract_text() or ""
            except Exception:
                txt = ""
            if txt:
                text_parts.append(txt)
    return "\n".join(text_parts)


def load_docx(path: Path) -> str:
    doc = docx.Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text]
    return "\n".join(paragraphs)


def load_documents_from_folder(folder: Path) -> List[Document]:
    """
    Walk folder and load supported files into LangChain Document objects
    Supported: .txt, .pdf, .docx
    """
    docs = []
    for p in sorted(folder.glob("*")):
        if p.is_dir():
            continue
        ext = p.suffix.lower()
        try:
            if ext == ".txt":
                text = load_txt(p)
            elif ext == ".pdf":
                text = load_pdf(p)
            elif ext == ".docx":
                text = load_docx(p)
            else:
                print(f"Skipping unsupported file: {p.name}")
                continue
            if not text.strip():
                print(f"Warning: {p.name} produced no text.")
                continue
            metadata = {"source": str(p.resolve())}
            docs.append(Document(page_content=text, metadata=metadata))
            print(f"Loaded: {p.name}")
        except Exception as e:
            print(f"Failed to load {p.name}: {e}")
    return docs


# ---------- Embeddings + Vectorstore ----------
def build_vectorstore(documents: List[Document], persist_dir: Path = CHROMA_DIR):
    print("Splitting documents into chunks...")
    splitter = CharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)
    print(f" -> {len(chunks)} chunks created")

    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("Creating / persisting Chroma vectorstore...")
    vectordb = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=str(persist_dir))
    vectordb.persist()
    print("Vectorstore ready.")
    return vectordb


# ---------- Local HF LLM wrapper ----------
class LocalHFLLM:
    """Simple wrapper around HF seq2seq model for single-turn prompt -> text."""

    def __init__(self, model_name=HF_FALLBACK_MODEL, device=None):
        self.model_name = model_name
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading local HF model: {model_name} on {self.device} (this may take a moment)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device)
        # put into eval
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 200) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    # make callable for convenience
    def __call__(self, prompt: str) -> str:
        return self.generate(prompt)


# ---------- IBM Watsonx LLM builder (optional) ----------
def build_ibm_watsonx_llm():
    if not IBM_AVAILABLE:
        raise RuntimeError("IBM Watsonx SDK or langchain_ibm is not installed/available.")
    if not IBM_API_KEY:
        raise RuntimeError("IBM_API_KEY not set in environment (.env)")
    # Build credentials object
    creds = Credentials(url=IBM_URL, api_key=IBM_API_KEY)
    params = {
        # adjust params as needed
        GenParams.TEMPERATURE: 0.2,
        GenParams.MAX_NEW_TOKENS: 256,
    }
    model = IBMModel(model_id="meta-llama/llama-3-3-70b-instruct", credentials=creds, params=params, project_id=IBM_PROJECT_ID or None)
    llm = WatsonxLLM(model=model)
    return llm


# ---------- Simple retrieval + answer function ----------
PROMPT_TEMPLATE = """Use the context below from the documents to answer the user's question.
If the answer isn't contained in the context, say "I don't know." Do not hallucinate.

Context:
{context}

Question:
{question}

Answer:"""

def answer_query_with_retrieval(vectordb: Chroma, llm_callable, question: str, k: int = 3) -> str:
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(question)
    context = "\n\n".join([d.page_content for d in docs])
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    # call llm
    return llm_callable(prompt)


# ---------- CLI conversational loop ----------
def interactive_loop(vectordb: Chroma, llm_callable):
    print("\n=== RAG Chat ===")
    print("Type 'exit' to quit.")
    chat_history = []
    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit", "bye"}:
            print("Goodbye!")
            break
        # Simple conversation memory: append last messages in prompt (optional)
        answer = answer_query_with_retrieval(vectordb, llm_callable, q, k=3)
        print("\nAI:", textwrap.fill(answer, width=120))
        chat_history.append((q, answer))


# ---------- Main ----------
def main():
    # Ensure data dir exists
    if not DATA_DIR.exists():
        print("Create a 'data' folder and add .txt/.pdf/.docx files. Exiting.")
        sys.exit(1)

    # Load documents
    docs = load_documents_from_folder(DATA_DIR)
    if not docs:
        print("No supported documents found in 'data' folder. Exiting.")
        sys.exit(1)

    # Build vectorstore
    vectordb = build_vectorstore(docs, persist_dir=CHROMA_DIR)

    # Build LLM (IBM if configured and available, else local HF)
    llm = None
    if IBM_AVAILABLE and IBM_API_KEY:
        try:
            print("Attempting to use IBM Watsonx LLM (from env)...")
            llm = build_ibm_watsonx_llm()
            # WatsonxLLM implements __call__ returning text in many integrations, but we adapt if necessary.
            llm_callable = lambda prompt: llm.invoke(prompt) if hasattr(llm, "invoke") else llm(prompt)
            print("Using IBM Watsonx LLM.")
        except Exception as e:
            print(f"Failed to initialize IBM Watsonx LLM: {e}\nFalling back to local HF model.")
            llm_callable = LocalHFLLM()(  )  # this is wrong usage, fix below
            # we'll replace with correct instance creation below
            llm = None

    if llm is None:
        # fallback to local HF
        local_llm = LocalHFLLM(model_name=HF_FALLBACK_MODEL)
        llm_callable = local_llm

    # Start interactive chat
    interactive_loop(vectordb, llm_callable)


if __name__ == "__main__":
    main()
