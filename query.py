from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# 1.Recreate the Same embedding model
embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")

# 2.Load the FAISS index folder you created earlier
db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization = True)

# 3.Ask a question  
while True:
    query = input("Ask a question or type exit: ")

    if query.lower() == "exit":
        break
    results = db.similarity_search(query, k=1)

# 4.Print what retrieved
for i, doc in enumerate(results, start = 1):
    print(f"\n ---Results {i} ---")
    print("Source:", doc.metadata)
    print(doc.page_content)