# rag_simple.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

# 0. Config
PDF_PATH = "cnpyq.pdf"    # your PDF
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4                 # number of retrieved chunks to use

# 1. Load PDF -> documents
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chunks = splitter.split_documents(docs)

# 3. Create embeddings (local sentence-transformers)
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Build FAISS vectorstore
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

# 5. Prepare local Llama (Ollama)
llm = Ollama(model="llama2")

def build_prompt(context: str, question: str) -> str:
    return f"""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not present in the context, reply: "I don't know."

Context:
{context}

Question:
{question}

Answer:"""

print("PDF indexed. Type questions (or 'exit'):")

while True:
    q = input("\nQuestion: ")
    if q.strip().lower() == "exit":
        break

    # 6. Retrieve relevant chunks
    relevant_docs = retriever.invoke(q)


    # 7. Build context from retrieved docs (keep order and truncate if needed)
    context_pieces = []
    for d in relevant_docs:
        # each `d` is a Document with `page_content` and metadata
        context_pieces.append(d.page_content.strip())
    context = "\n\n---\n\n".join(context_pieces)

    prompt = build_prompt(context, q)

    # 8. Call LLM directly
    # Ollama wrapper supports a simple call with the prompt string
    resp = llm.generate([prompt])
    # if this raises, use llm.invoke({"input": prompt}) or llm.generate([prompt])
    # resp may be a string or an object depending on version; attempt to extract text
    answer = resp if isinstance(resp, str) else getattr(resp, "text", None) or str(resp)

    print("\nAnswer:\n", answer.strip())
