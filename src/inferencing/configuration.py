import os

from dotenv import load_dotenv

load_dotenv()

MAX_CONCURRENCY: int = 1
"""
Maximum number of inference requests the module processes at the same time.
"""

TIMEOUT: int = 3
"""
Timeout for inference calls. The unit is not stated in the code, so confirm whether it is seconds.
"""

VECTOR_NAME: str = "rag-app"
"""
Name of the Qdrant named vector that holds the embeddings. Must match the name used when the store was built.
"""

RETRIEVER_K: int = 4
"""
Number of most similar document chunks retrieved for each question.
"""

STARTUP_TEST_QUESTION: str = "What operating systems does nx-ng-starter support?"
"""
Question sent at startup to confirm the retrieval and answering pipeline works end to end.
"""

QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
"""
Base URL of the Qdrant server. Overridable with the QDRANT_URL environment variable.
"""

QDRANT_API_KEY: str | None = os.getenv("QDRANT_API_KEY", None)
"""
API key for read-write access to Qdrant. None means no key is sent.
"""

QDRANT_API_KEY_READ_ONLY: str | None = os.getenv("QDRANT_API_KEY_READ_ONLY", None)
"""
API key with read-only access to Qdrant, for paths that only query the collection. None if not set.
"""

QDRANT_COLLECTION_NAME: str = os.getenv("QDRANT_COLLECTION_NAME", "rag-app-py")
"""
Name of the Qdrant collection that stores the document chunks.
"""

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
"""
Base URL of the Ollama server. Overridable with the OLLAMA_BASE_URL environment variable.
"""

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3:4b")
"""
Chat model that generates the answers.
"""

OLLAMA_ROUTING_MODEL: str = os.getenv("OLLAMA_ROUTING_MODEL", "qwen3:1.7b")
"""
Smaller chat model used for routing decisions. The code does not say exactly which decisions, so check the routing logic.
"""

OLLAMA_EMBEDDING_MODEL: str = os.getenv(
    "OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b"
)
"""
Embedding model that converts text to vectors. Must be the same model used when the store was built.
"""

MAX_TOOL_ROUNDS: int = 5
"""
Maximum number of tool-calling rounds allowed while answering a single request.
"""

APPLICATION_HOST: str = "0.0.0.0"
"""
Address the application server binds to. 0.0.0.0 listens on all network interfaces.
"""

APPLICATION_PORT: int = 8000
"""
Port the application server listens on.
"""

MCP_CLIENT_HOST: str = "127.0.0.1"
"""
Host the MCP client connects to.
"""

MCP_CLIENT_URL: str = f"http://{MCP_CLIENT_HOST}:{APPLICATION_PORT}/mcp/"
"""
Full URL of the MCP endpoint, built from the client host and application port. Must match the host and port the server is started on.
"""

MCP_CONNECT_RETRY_SECONDS: float = 1.0
"""
Delay between attempts to connect to the MCP server, in seconds.
"""

MLFLOW_URL: str = "http://127.0.0.1:5000"
"""
URL of the MLflow tracking server used for tracing.
"""
