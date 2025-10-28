import os
from langchain_community.document_loaders import PyPDFLoader

from langchain_community.document_loaders import DirectoryLoader

loader = DirectoryLoader("chat/assets/", glob="*.pdf", loader_cls=PyPDFLoader)
pages = loader.load()
print(f"✅ Loaded {len(pages)} total pages from PDF(s).")

from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(pages)
print(f"📄 Text split into {len(docs)} chunks.")



from langchain_community.embeddings import HuggingFaceEmbeddings

# Load default embedding model (MiniLM)
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print ("mini llm installed ")
# downloads the huggingfaceEmveddings 438 mb 😣



from langchain.vectorstores import FAISS

# Create vector DB from chunks
vectorstore = FAISS.from_documents(docs, embeddings)

# Save locally for reuse
faiss_dir = "vectorstore/faiss_index"
vectorstore.save_local("chat/faiss_index_file")

print(f"✅ FAISS index saved to: {os.path.abspath(faiss_dir)}")
print("🎉 Done! You can now run interface.py to chat with your data.")