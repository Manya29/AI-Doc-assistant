from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama

loader = PyPDFLoader("data/docs/sample.pdf")
documents = loader.load()

text = "\n".join(doc.page_content for doc in documents)

print("PDF loaded successfully!")
print("Number of pages:", len(documents))
print("Characters:", len(text))

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

prompt = f"""
Summarize this document in 5 simple bullet points.

Document:
{text[:4000]}
"""

print("Sending document to Qwen...")

response = llm.invoke(prompt)

print("\nSUMMARY:\n")
print(response.content)