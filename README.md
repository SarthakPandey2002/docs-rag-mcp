# docs-rag-mcp

Ask questions about the FastAPI documentation and get answers with citations.
Hybrid retrieval (vector + keyword search), an eval harness that measures retrieval quality,
and the same search exposed as an MCP server.

Status: scaffolding (nothing deployed yet).

## Layout
- backend/  FastAPI app (retrieval, agent, MCP server)
- frontend/ Next.js chat UI (added later)
- docs/     notes, eval results, design decisions
