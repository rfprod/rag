import argparse
import logging
import requests


from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.documents import Document

from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings
from mlflow.entities import SpanType

import src.inferencing.skills as skills_module
import src.inferencing.configuration as configuration_module
import src.inferencing.mlflow_tracing as mlflow_tracing_module

logger = logging.getLogger(__name__)


def load_markdown_urls(urls: list[str]) -> list[Document]:
    """Fetch raw Markdown from public URLs and wrap each one as a LangChain Document.

    Each URL is requested with a 30-second timeout. The response body becomes
    the document's ``page_content``, and the URL is stored in
    ``metadata["source"]`` so each document can be traced to its origin.

    URLs are fetched one at a time in the order given. The first failed request
    raises an exception, so no documents are returned for the remaining URLs.

    Args:
        urls: Public URLs that point to raw Markdown files, such as
            ``https://raw.githubusercontent.com/...`` links. Responses are
            stored as-is, so a URL that returns HTML rather than Markdown
            will produce a document containing HTML.

    Returns:
        One Document per URL, in the same order as ``urls``.

    Raises:
        requests.HTTPError: If any URL returns a 4xx or 5xx status code.
        requests.RequestException: If a request fails because of a connection
            error or a timeout.
    """

    docs: list[Document] = []

    for url in urls:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        docs.append(
            Document(
                page_content=response.text,
                metadata={"source": url},
            )
        )

    return docs


@mlflow_tracing_module.trace(name="build_vector_store", span_type=SpanType.EMBEDDING)
def build_vector_store(recreate: bool = False) -> QdrantVectorStore:
    """Build a Qdrant vector store from the markdown documentation of each skill.

    Loads the markdown pages for every skill URL, tags each document with its
    skill name, and splits the documents into chunks of up to 250 tokens using
    the tiktoken encoder. The chunks are embedded with the configured Ollama
    embedding model and written to the configured Qdrant collection. Span
    attributes describing the run (skill, document, and chunk counts, the
    embedding model, and the collection name) are recorded for MLflow tracing.

    Args:
        recreate: If True, the Qdrant collection is deleted and recreated before
            the documents are added. If False, the documents are added to the
            existing collection. Defaults to False.

    Returns:
        A QdrantVectorStore backed by the configured collection, populated with
        the embedded document chunks.
    """

    logger.info(f"Building vector store with recreate = {recreate}.")

    docs_list: list[Document] = []
    for url, skill in skills_module.skill_urls.items():
        documents = load_markdown_urls([url])
        for doc in documents:
            doc.metadata["skill"] = skill
        docs_list.extend(documents)

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )

    doc_splits = text_splitter.split_documents(docs_list)

    embedding = OllamaEmbeddings(
        base_url=configuration_module.OLLAMA_BASE_URL,
        model=configuration_module.OLLAMA_EMBEDDING_MODEL,
    )

    mlflow_tracing_module.set_span_attributes(
        skill_count=len(skills_module.skill_urls),
        document_count=len(docs_list),
        chunk_count=len(doc_splits),
        embedding_model=configuration_module.OLLAMA_EMBEDDING_MODEL,
        collection_name=configuration_module.QDRANT_COLLECTION_NAME,
        force_recreate=recreate,
    )

    return QdrantVectorStore.from_documents(
        documents=doc_splits,
        embedding=embedding,
        force_recreate=recreate,
        collection_name=configuration_module.QDRANT_COLLECTION_NAME,
        url=configuration_module.QDRANT_URL,
        api_key=configuration_module.QDRANT_API_KEY,
        vector_name=configuration_module.VECTOR_NAME,
    )


def main() -> None:
    """Run the vector store build from the command line.

    Parses the command-line arguments and calls build_vector_store with the
    parsed recreate flag. Pass --recreate to delete and rebuild the Qdrant
    collection before the documents are embedded. Without it, the documents
    are added to the existing collection.

    Returns:
        None. The vector store is built as a side effect.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the Qdrant collection before embedding.",
    )
    args = parser.parse_args()

    build_vector_store(recreate=args.recreate)


if __name__ == "__main__":
    mlflow_tracing_module.configure_tracing()
    main()
