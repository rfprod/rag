FROM ollama/ollama:0.40.22

##
# This container image needs three environment variables provided at runtime to operate:
# - QDRANT_URL
# - QDRANT_API_KEY
# - QDRANT_API_KEY_READ_ONLY
# - QDRANT_COLLECTION_NAME
# - OLLAMA_BASE_URL
# - OLLAMA_MODEL
# - OLLAMA_EMBEDDING_MODEL
##

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

COPY /src/inferencing ./src/inferencing
COPY /requirements.txt ./

RUN apt-get update \
    && apt-get install -y --no-install-recommends software-properties-common gnupg dirmngr curl ca-certificates \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3.12 python3.12-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 --version \
    && python3.12 -m venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
  PYTHONPATH=/app

RUN python -m pip install --no-cache-dir -r ./requirements.txt \
    && rm -rf /var/lib/apt/lists/*

COPY /tools/docker/entrypoint.sh ./
RUN chmod +x ./entrypoint.sh

EXPOSE 8000
HEALTHCHECK --interval=5m --timeout=3s CMD curl --fail http://localhost:8000 || exit 1
ENTRYPOINT []
CMD ["/app/entrypoint.sh"]
