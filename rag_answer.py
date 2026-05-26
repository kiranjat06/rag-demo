from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Load FAISS database
db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# Load Ollama model
llm = OllamaLLM(model="llama3.2:1b")

print("Everything loaded successfully")

# Chat loop
while True:
    question = input("\nAsk a question or type exit: ")

    if question.lower() == "exit":
        break

    # Retrieve relevant chunks
    results_with_scores = db.similarity_search_with_score(question, k=4)
    results = []

    for doc, score in results_with_scores:
        if score < 2.0:
            results.append(doc)

    # Combine retrieved text
    context = "\n\n".join([doc.page_content for doc in results])

    if len(results) == 0:
        context = "No relevant context found in documents."

    # Prompt
    prompt = f"""
Answer the question using the context below.
If the context is related to the question, use it to answer.
Only say "I could not find this in the provided documents, so I am answering from general knowledge."
whem the context is completely unrelated.

Context:
{context}

Question:
{question}

Answer:
"""

    # Generate answer
    answer = llm.invoke(prompt)

    # Print answer
    print("\n--- Answer ---")
    print(answer)

    # Print sources
    print("\n--- Sources ---")
    for doc in results:
        print(doc.metadata)
