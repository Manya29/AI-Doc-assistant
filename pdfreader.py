from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("doc-ai/sample.pdf")
documents = loader.load()

print("Number of pages:", len(documents))
print("\nFirst page:\n")
print(documents[0].page_content)