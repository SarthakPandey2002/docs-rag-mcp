from fastapi import FastAPI

app = FastAPI(title="docs-rag-mcp")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
