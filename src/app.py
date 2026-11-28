import os
import re

import logging

import subprocess
import sys

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from langchain_ollama import OllamaEmbeddings

from langchain_ollama import ChatOllama
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSerializable
from langchain_core.messages import ToolMessage


import skills as skills_module
import configuration as configuration_module


from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.tools import load_mcp_tools

logger = logging.getLogger(__name__)


def skill_filter(skill: str) -> models.Filter:
    """Build a Qdrant filter that keeps only records tagged with a given skill.

    The filter checks the ``metadata.skill`` field of each stored record's
    payload and keeps only records whose value is exactly equal to ``skill``.
    It is intended to be passed as the ``query_filter`` argument of a search
    or scroll call so that vector results are restricted to one skill.

    The match is exact and case-sensitive. ``"Python"`` will not match a record
    stored as ``"python"``, and partial strings will not match. Normalize skill
    names before indexing and before filtering if you need consistent matches.

    Args:
        skill: The skill name to match, such as ``"python"`` or ``"sql"``.
            Must equal the value stored in ``metadata.skill`` exactly.

    Returns:
        A ``models.Filter`` with a single ``must`` condition requiring
        ``metadata.skill`` to equal ``skill``. Records that lack the field
        or have a different value are excluded.

    Example:
        >>> filter = skill_filter("python")
        >>> results = client.search(
        ...     collection_name="candidates",
        ...     query_vector=embedding,
        ...     query_filter=filter,
        ...     limit=5,
        ... )
    """

    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.skill",
                match=models.MatchValue(value=skill),
            )
        ]
    )


class RAGApplication:
    """Retrieval-augmented generation (RAG) application that answers questions.

    The application selects a retriever based on the skill supplied with each
    question, fetches the relevant documents, and passes them together with
    the question to a language model chain that generates the answer.

    Attributes:
        default_retriever: The retriever used when a question has no skill, or
            when its skill has no dedicated retriever.
        scoped_retrievers: Mapping of skill names to dedicated retrievers.
        rag_chain: A runnable chain that accepts a dict with ``"question"``
            and ``"documents"`` keys (both strings) and returns the answer
            as a string.

    Example:
        >>> app = RAGApplication(
        ...     default_retriever=general_retriever,
        ...     scoped_retrievers={"python": python_retriever},
        ...     rag_chain=chain,
        ... )
        >>> app.run("How do I open a file?", skill="python")
    """

    def __init__(
        self,
        default_retriever: VectorStoreRetriever,
        scoped_retrievers: dict[str, VectorStoreRetriever],
        prompt: ChatPromptTemplate,
        llm: ChatOllama,
    ):
        """Initialize the application with its retrievers, prompt, and model.

        Sets up the retrievers used to fetch documents, the chat prompt, and the
        Ollama model. It also prepares the regular expressions used to strip
        reasoning blocks from model output.

        Args:
            default_retriever: The retriever used for questions that have no
                skill or whose skill has no dedicated retriever.
            scoped_retrievers: Mapping of skill names to retrievers. Should not
                include a ``"default"`` entry, since the fallback retriever is
                passed separately as ``default_retriever``.
            prompt: The chat prompt template used to build the model input from
                the question and retrieved documents.
            llm: The Ollama chat model that generates the answer.
        """

        self.default_retriever = default_retriever
        self.scoped_retrievers = scoped_retrievers
        self.prompt = prompt
        self.llm = llm
        self.llm_with_tools = None
        self.tools_by_name = {}
        self.formatting: dict[str, re.Pattern[str]] = {}
        self.formatting["THINK_BLOCK"] = re.compile(r"<think>.*?</think>", re.DOTALL)
        self.formatting["UNCLOSED_THINK"] = re.compile(r"<think>.*\Z", re.DOTALL)

    def _clean_response(self, raw_answer: str) -> str:
        """Remove reasoning blocks and wrapping quotes from a raw model response.

        Strips complete ``<think>`` blocks and any unclosed reasoning that was cut
        off before its closing tag. The remaining text is trimmed of surrounding
        whitespace. If the whole answer is wrapped in matching quotes or backticks,
        those are removed too.

        Args:
            raw_answer: The unprocessed response text from the model.

        Returns:
            The cleaned answer. If either regular expression is missing from
            ``self.formatting``, the raw answer is returned unchanged.
        """

        think_block = self.formatting.get("THINK_BLOCK")
        unclosed_think = self.formatting.get("UNCLOSED_THINK")

        if think_block is None:
            logger.exception("Regular expression for the THINK_BLOCK is None.")
            return raw_answer

        if unclosed_think is None:
            logger.exception("Regular expression for the UNCLOSED_THINK is None.")
            return raw_answer

        text = think_block.sub("", raw_answer)
        text = unclosed_think.sub("", text)  # drop reasoning truncated before </think>
        text = text.strip()

        # Remove quotes only if they wrap the whole answer
        if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
            text = text[1:-1].strip()

        return text

    def _content_to_text(self, content: str | list[str | dict]) -> str:
        """Convert message content into a single plain text string.

        A string is returned unchanged. A list may contain strings and dictionaries.
        Strings are included as-is. Dictionaries are included only when their "type"
        is "text", in which case their "text" value is used. Other block types, such
        as images, are skipped.

        Args:
            content: A string, or a list of strings and content block dictionaries.

        Returns:
            The text from all parts joined together with no separator. Returns an
            empty string for text blocks that have no "text" key.
        """

        if isinstance(content, str):
            return content

        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)

    async def attach_tools(self, session) -> None:
        """Load the MCP tools from an initialized session and bind them to the model."""
        tools = await load_mcp_tools(session)
        self.tools_by_name = {t.name: t for t in tools}
        self.llm_with_tools = self.llm.bind_tools(tools)

    async def run(self, question: str, skill: str | None) -> str:
        """Answer a question using retrieved documents and, if needed, MCP tools.

        The retriever is selected by exact match on ``skill``, falling back to
        ``default_retriever``. The model may call MCP tools for up to
        ``MAX_TOOL_ROUNDS`` rounds before giving its final answer. If the tools
        haven't been attached yet, the plain model is used.

        The final output has any ``<think>...</think>`` blocks removed, is
        stripped of surrounding whitespace, quotes, backticks, and periods, and
        is converted to lowercase.

        Args:
            question: The user's question.
            skill: The skill the question relates to, or ``None``.

        Returns:
            The cleaned answer in lowercase.

        Raises:
            ValueError: If the selected retriever is ``None``.
        """
        retriever = (
            self.scoped_retrievers.get(skill)
            if skill in self.scoped_retrievers
            else self.default_retriever
        )

        if retriever is None:
            raise ValueError(
                "Something went wrong. There are no suitable retrievers to serve the request."
            )

        documents = await retriever.ainvoke(question)
        doc_texts = "\n".join([doc.page_content for doc in documents])
        messages = self.prompt.invoke(
            {"question": question, "documents": doc_texts}
        ).to_messages()

        model = self.llm_with_tools if self.llm_with_tools is not None else self.llm

        raw_answer: str = ""
        for _ in range(configuration_module.MAX_TOOL_ROUNDS):
            ai_message = await model.ainvoke(messages)
            messages.append(ai_message)

            if not ai_message.tool_calls:
                raw_answer = self._content_to_text(ai_message.content)
                break

            for call in ai_message.tool_calls:
                tool = self.tools_by_name.get(call["name"])
                if tool is None:
                    result = f"Error: unknown tool '{call['name']}'."
                else:
                    try:
                        result = await tool.ainvoke(call["args"])
                    except Exception as exc:
                        result = f"Error while running the tool: {exc}"
                messages.append(
                    ToolMessage(content=str(result), tool_call_id=call["id"])
                )
        else:
            raw_answer = "I couldn't complete the request within the allowed number of tool calls."

        return self._clean_response(raw_answer)


rag_application: RAGApplication | None = None


async def initialize() -> None:
    """Initialize the RAG application and store it in the module-level global.

    This function must be called exactly once during application startup, before
    any code reads ``rag_application``. It performs these steps in order:

    1. Connects to Qdrant at the ``QDRANT_URL`` environment variable, defaulting
       to ``http://localhost:6333``, using ``QDRANT_API_KEY`` if it is set.
    2. Checks whether the collection for embeddings exists. If the collection is
       missing (HTTP 404), runs ``embeddings.py`` in the same directory as this
       module in a subprocess to create it. Any other error is re-raised.
    3. Builds an Ollama embedding model (``embeddinggemma:latest``) and a Qdrant
       vector store on top of the collection.
    4. Creates a default retriever returning the top 4 chunks, and one
       skill-scoped retriever per skill in ``skills_module.skill_urls``, each
       filtered with ``skill_filter(skill)``. The default retriever is stored
       under the key ``"default"``.
    5. Builds the RAG chain from a prompt template, a chat model
       (``gemma3n:latest``, temperature 0), and a string output parser.
    6. Assigns the resulting ``RAGApplication`` to the module-level
       ``rag_application`` global.
    7. Runs a startup test question against the new application and prints the
       question and answer. This test requires the LLM to be reachable.

    Side effects:
        Sets the global ``rag_application``. Writes status messages to standard
        output. May start a subprocess that embeds documents and writes to
        Qdrant.

    Raises:
        RuntimeError: If ``embeddings.py`` exits with a non-zero status while
            the collection is being created.
        Exception: Any error from the Qdrant client other than a 404 for the
            embeddings collection, and any error from the Ollama models or the
            startup test question, is propagated unchanged.
    """

    global rag_application

    if rag_application is not None:
        return

    qdrant_client = QdrantClient(
        url=configuration_module.QDRANT_URL,
        api_key=configuration_module.QDRANT_API_KEY,
    )

    try:
        qdrant_client.get_collection(
            collection_name=configuration_module.QDRANT_COLLECTION_NAME
        )
    except Exception as e:
        if isinstance(e, UnexpectedResponse) and getattr(e, "status_code", None) == 404:
            print(
                f"[i] Qdrant collection `{configuration_module.QDRANT_COLLECTION_NAME}` not found. Creating embeddings..."
            )
            script_dir = os.path.dirname(os.path.abspath(__file__))
            result = subprocess.run(
                [sys.executable, os.path.join(script_dir, "embeddings.py")],
                capture_output=True,
                text=True,
                cwd=script_dir,
            )
            print(result.stdout)
            if result.returncode != 0:
                print("[err] embeddings.py failed:")
                print(result.stderr)
                raise RuntimeError("embeddings.py failed during startup.")
            print(
                f"[i] Collection `{configuration_module.QDRANT_COLLECTION_NAME}` created. Continuing with startup..."
            )
        else:
            raise

    embedding = OllamaEmbeddings(
        base_url=configuration_module.OLLAMA_BASE_URL,
        model=configuration_module.OLLAMA_EMBEDDING_MODEL,
    )

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=configuration_module.QDRANT_COLLECTION_NAME,
        embedding=embedding,
        vector_name=configuration_module.VECTOR_NAME,
    )
    default_retriever = vector_store.as_retriever(k=configuration_module.RETRIEVER_K)

    info = qdrant_client.get_collection(
        collection_name=configuration_module.QDRANT_COLLECTION_NAME
    )
    vectors_config = info.config.params.vectors
    print(vectors_config)
    if vectors_config is None:
        raise RuntimeError(
            f"Collection `{configuration_module.QDRANT_COLLECTION_NAME}` has no vector configurations."
        )

    if isinstance(vectors_config, dict):
        if configuration_module.VECTOR_NAME in vectors_config:
            vectors_config = vectors_config[configuration_module.VECTOR_NAME]
        else:
            raise RuntimeError(
                f"Collection `{configuration_module.QDRANT_COLLECTION_NAME}` uses named vectors, "
                f"but vector `{configuration_module.VECTOR_NAME}` is not found in the vectors configuration."
            )

    stored_size = vectors_config.size

    query_size = len(embedding.embed_query("dimension check"))
    if stored_size != query_size:
        raise RuntimeError(
            f"Collection vector size {stored_size} does not match embedding model "
            f"output {query_size}. Re-index or point `QDRANT_COLLECTION_NAME` at a matching collection."
        )

    SYSTEM = (
        "You are an assistant for question-answering tasks. "
        "You have tools that can read files. If the user asks about a file, "
        "call the appropriate tool with the file path before concluding it is unavailable. "
        "Use the retrieved documents for conceptual questions. "
        "If you still don't know, say so. Keep the final answer to three sentences or fewer."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM),
            ("human", "Documents:\n{documents}\n\nQuestion: {question}"),
        ]
    )

    llm = ChatOllama(
        base_url=configuration_module.OLLAMA_BASE_URL,
        model=configuration_module.OLLAMA_MODEL,
        temperature=0,
    )

    skill_scoped_retrievers = {
        skill: vector_store.as_retriever(
            search_kwargs={
                "k": configuration_module.RETRIEVER_K,
                "filter": skill_filter(skill),
            }
        )
        for _, skill in skills_module.skill_urls.items()
    }

    rag_application = RAGApplication(
        default_retriever, skill_scoped_retrievers, prompt, llm
    )

    question: str = "What operating systems does nx-ng-starter support?"
    answer = await rag_application.run(question, None)
    print("--- startup test ---")
    print("Question:", question)
    print("Answer:", answer.strip())
    print("--- startup test ---")
