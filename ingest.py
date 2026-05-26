#from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1.load document
docs_folder = Path("docs")
pdfs_folder = Path("pdfs")
documents = []

for file_path in docs_folder.glob("*.txt"):
    loader = TextLoader(str(file_path), encoding = "utf-8")
    documents.extend(loader.load())
for file_path in pdfs_folder.glob("*.pdf"):
    loader = PyPDFLoader(str(file_path))
    documents.extend(loader.load())

# 2.Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
docs = text_splitter.split_documents(documents)

# 3.Creat embedding model
embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")

# 4.Create FAISS vector store
vectorstore = FAISS.from_documents(docs, embeddings)

# 5.Save index locally
vectorstore.save_local("faiss_index")

print("Vector store created and saved.")