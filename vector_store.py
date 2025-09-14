import csv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document

def create_vector_store():
    # Load embeddings model
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Load anime data
    documents = []
    with open("anime_dataset.csv", newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = f"Title: {row['title']}\nDescription: {row['description']}\nGenre: {row['genre']}"
            doc = Document(
                page_content=text,
                metadata={"title": row["title"], "genre": row["genre"]}
            )
            documents.append(doc)

    # Create Chroma vector store
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    vectorstore.persist()
    print("✅ Vector store created and persisted to ./chroma_db")
    return vectorstore

if __name__ == "__main__":
    create_vector_store()