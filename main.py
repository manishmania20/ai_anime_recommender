from fastapi import FastAPI, Query
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from starlette_exporter import PrometheusMiddleware, handle_metrics
import uvicorn

app = FastAPI(title="AI Anime Recommender")

# Add Prometheus metrics middleware
app.add_middleware(PrometheusMiddleware)
app.add_route("/metrics", handle_metrics)

# Load vector store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Define recommendation endpoint
@app.get("/recommend")
async def recommend_anime(
    query: str = Query(..., description="What kind of anime are you looking for?")
):
    """
    Recommend top 5 anime based on semantic similarity to query.
    """
    docs = retriever.invoke(query)
    results = [
        {
            "title": doc.metadata["title"],
            "genre": doc.metadata["genre"],
            "description": doc.page_content.split("\n")[1].replace("Description: ", ""),
            "score": doc.metadata.get("score", "N/A")  # Add later if using similarity scores
        }
        for doc in docs
    ]
    return {"query": query, "recommendations": results}

# Simple root endpoint
@app.get("/")
async def root():
    return {"message": "Welcome to AI Anime Recommender! Try /recommend?query=space+adventure"}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)