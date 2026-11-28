from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

loader = PyPDFLoader("data/docs/sample.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
   chunk_size=1000,
chunk_overlap=200
)

chunks = splitter.split_documents(documents)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="my_documents_v2"
)

print("Documents stored in ChromaDB!")
print("Chunks stored:", len(chunks))

question = input("\nAsk a question about the PDF: ")

results = vectorstore.similarity_search(
    question,
    k=5
)

print("\n--- RETRIEVED CHUNKS ---\n")

for i, doc in enumerate(results, 1):
    print(f"--- Chunk {i} ---")
    print(doc.page_content)
    print()
    
    from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

context = "\n\n".join(
    doc.page_content for doc in results
)

prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{question}

If the answer is not present in the context, say:
"I don't know based on the provided document."
"""

response = llm.invoke(prompt)

print("\n--- FINAL ANSWER ---\n")
print(response.content)