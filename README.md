# RAG application based on Ollama

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Python Retrieval-Augmented Generation (RAG) application that uses Ollama for local models, LangChain for orchestration, and Qdrant for vector search. It includes a FastAPI server with a browser UI, MCP tools, skill-based retrieval routing, a DVC pipeline that generates synthetic training data, LoRA post-training with context distillation, optional MLflow tracing, and a Triton Server container for testing models on CPU.

## Requirements

[![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
&nbsp;[![uv](https://img.shields.io/badge/uv-0.12.4+-121021?logo=uv&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
&nbsp;[![Git](https://img.shields.io/badge/git-2.43.0+-F1502F?logo=git&logoColor=orange)](https://git-scm.com/)
&nbsp;[![Bash](https://img.shields.io/badge/Bash-5.2.21+-121021?logo=gnu-bash&logoColor=white)](https://www.gnu.org/software/bash/)
&nbsp;[![Docker](https://img.shields.io/badge/Docker-29.10.2+-2496ED?logo=docker&logoColor=blue)](https://docs.docker.com/engine/install)
&nbsp;[![Ollama](https://img.shields.io/badge/Ollama-0.40.25+-121021?logo=ollama&logoColor=white)](https://ollama.com/download)
&nbsp;[![Hugging Face CLI](https://img.shields.io/badge/Hugging%20Face%20CLI-2.6.0+-FFD21E?logo=huggingface&logoColor=yellow)](https://github.com/huggingface/huggingface_hub)
&nbsp;[![Commitizen](https://img.shields.io/badge/Commitizen-4.20.5+-804080)](https://pypi.org/project/commitizen/)

## How it fits together

The project has four parts that build on each other:

1. **Dataset Forge** (`src/dataset_forge`) generates question-and-answer pairs for each skill using a teacher model served by Ollama, then validates and splits them.
2. **Training** (`src/training`) fine-tunes a small base model with LoRA on those pairs and merges the adapter into a standalone model.
3. **Testing** (`tools/triton`) serves the merged model in a CPU-only Triton container so you can check its output. Training must finish first.
4. **Inferencing** (`src/inferencing`) runs the RAG application: it routes each question to a skill, retrieves matching documents from Qdrant, and answers with Ollama.

You can run Inferencing on its own. Dataset Forge and Training are only needed if you want to build your own fine-tuned model.

## Repository layout

- `src/dataset_forge/`: data generation stages (`fetch_skills`, `seeds`, `generate`, `validate`, `split`)
- `src/training/`: LoRA fine-tuning (`low_rank_adaptation.py`) and merging (`merge.py`)
- `src/inferencing/`: FastAPI app (`api.py`), RAG logic (`app.py`), indexing (`embeddings.py`), MCP server (`mcp_server.py`), skill routing (`skill_router.py`), skill definitions (`skills.py`), and the browser UI in `static/`
- `tools/`: Docker build and run scripts, plus the Triton startup script
- `params.yaml`: dataset and pipeline parameters, including skill URLs and SHA-256 digests
- `dvc.yaml` / `dvc.lock`: DVC pipeline definition and locked state

### `/src` directory content

```bash
$ tree ./src
./src/
├── dataset_forge
│   ├── configuration.py
│   ├── fs_util.py
│   ├── skills_util.py
│   ├── stages
│   │   ├── fetch_skills.py
│   │   ├── generate.py
│   │   ├── seeds.py
│   │   ├── split.py
│   │   └── validate.py
│   └── teacher.py
├── inferencing
│   ├── api.py
│   ├── app.py
│   ├── configuration.py
│   ├── embeddings.py
│   ├── mcp_server.py
│   ├── mlflow_tracing.py
│   ├── skill_router.py
│   ├── skills.py
│   ├── start.sh
│   └── static
│       ├── index.css
│       ├── index.html
│       └── index.js
└── training
    ├── configuration.py
    ├── fs_util.py
    ├── low_rank_adaptation.py
    ├── merge.py
    └── start.sh
```

| File                                   | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dataset_forge/configuration.py`       | Defines the paths for every dataset stage, such as `.data/seeds/seeds.jsonl`, `.data/generated/raw.jsonl`, and `.data/final`, and loads `params.yaml` into a `PARAMS` dictionary.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `dataset_forge/fs_util.py`             | Provides `write_jsonl` and `read_jsonl` helpers that read and write UTF-8 JSON Lines files.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `dataset_forge/skills_util.py`         | Provides `load_skills`, which recursively reads every `.md` skill file under a directory and returns its ID, a truncated SHA-256 hash, and its text.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `dataset_forge/teacher.py`             | Provides a `chat` function that sends messages to a teacher model through Ollama, with fixed settings for temperature, seed, context size (8192 tokens), and optional JSON output.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `dataset_forge/stages/fetch_skills.py` | Downloads each skill file listed in `params.yaml`, verifies its SHA-256 digest, and saves it under `.data/skills`. It skips files that already match, and it raises an error on a digest mismatch.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `dataset_forge/stages/seeds.py`        | Asks the teacher model to write user requests for each skill, until each skill has 100 unique prompts. It saves progress to a partial file so it can resume, and it writes the final `seeds.jsonl`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `dataset_forge/stages/generate.py`     | Sends each seed prompt to the teacher model with the skill specification as the system message, and saves each answer as a user-assistant pair in `raw.jsonl`. It also resumes from a partial file and drops stale records.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `dataset_forge/stages/validate.py`     | Removes `<think>` blocks from each answer, rejects answers outside the configured length limits, and rejects duplicate prompts. It writes the kept rows to `clean.jsonl`, the rejected rows and reasons to `rejections.jsonl`, and summary counts to `validation.json`.                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `dataset_forge/stages/split.py`        | Shuffles each skill's rows with the configured seed, then splits them into train, eval, and test sets by the configured fractions, with at least one row per split per skill.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
|                                        |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `inferencing/api.py`                   | FastAPI entry point that serves the RAG application's HTTP endpoints (`/`, `/skills`, `/tools`, `/ui`), mounts the static files and the MCP server at `/mcp`, and manages startup and shutdown of the RAG and MCP components.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `inferencing/app.py`                   | Core RAG logic that connects to Qdrant and Ollama, builds skill-scoped retrievers, runs the question-answering chain with optional MCP tool calls, and cleans the model output.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `inferencing/configuration.py`         | Central settings module that loads environment variables from .env and defines defaults for Qdrant, Ollama, concurrency, retrieval, and MCP connection values. The MCP client URL is built from the application host and port.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `inferencing/embeddings.py`            | Indexing script that downloads the Markdown files listed in skills.py, splits them into chunks of about 250 tokens, embeds them with Ollama, and writes them to a Qdrant collection tagged with each document's skill.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `inferencing/mcp_server.py`            | Wraps the RAG application in a `FastMCP` server and registers five tools: `ask_knowledge_base`, `search_documents`, `list_skills`, `current_time`, and `read_file`. Blocking RAG calls run in worker threads under the same semaphore as the REST API, and `api.py` mounts the server at `/mcp`.                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `inferencing/mlflow_tracing.py`        | Provides opt-in MLflow tracing helpers controlled by the `RAG_MLFLOW_TRACING` environment variable, which enables tracing only when set to `1`, `true`, `yes`, or `on`. It exposes `@trace` for decorating functions with a named span and span type, `trace_methods` for wrapping every public method of a class as `<ClassName>.<method_name>`, and `set_span_attributes` for recording key-value data on the active span. `configure_tracing` sets the MLflow tracking URI, activates the `VECTOR_NAME` experiment from `configuration.py`, and calls `mlflow.autolog()`; it should run once at startup. When tracing is disabled, the decorators return the original functions unchanged and no MLflow calls are made. |
| `inferencing/skill_router.py`          | Chooses the most relevant skill for a question by asking a small local Ollama model to pick one from the list of skills. Replies that don't match a known skill return `None`, so the default retriever is used.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `inferencing/skills.py`                | Defines `skill_urls`, a mapping from each skill's `SKILL.md` URL to the skill name used to tag its chunks in Qdrant. The indexing script downloads these files, and the API, MCP server, and router use the names.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `inferencing/start.sh`                 | Starts the full local stack. It checks for an active Python virtual environment, installs Ollama if needed, and pulls the models `qwen3-embedding:0.6b`, `qwen3:1.7b`, and `qwen3:4b`. It then starts a Qdrant container named `qdrant-rag-app` with data stored in `~/qdrant`, optionally runs `src/embeddings.py`, waits for Qdrant to respond, and starts the API with `uvicorn api:app --reload`. Stopping the script stops and removes the Qdrant container and the `app-rag-net` network. It requires Docker, `curl`, and the `QDRANT_API_KEY` and `QDRANT_API_KEY_READ_ONLY` values, either in `.env` or the environment.                                                                                           |
| `inferencing/static/index.css`         | Styles the browser UI served at `/ui`. It provides a centred card layout, the question textarea, the skill selector, the submit button with a disabled state, and the result and error panels.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `inferencing/static/index.html`        | Is the markup for the browser UI served at `/ui`. It provides a question form with a textarea, a skill selector, and an Ask button, plus hidden containers for the answer and any error message. It loads `index.css` and `index.js` from `/static/`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `inferencing/static/index.js`          | Drives the browser UI. On load, it fills the skill dropdown from `/skills`. On submit, it sends the question and selected skill to `/`, then shows the answer or an error message while the request runs.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
|                                        |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `training/configuration.py`            | Holds training settings such as the base model (`Qwen/Qwen3-0.6B` by default), epochs, learning rate, and max length, most of which can be overridden with environment variables. It also defines the output and dataset paths.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `training/fs_util.py`                  | Provides file and directory helpers, including existence checks, a confirmed delete of all files in a directory, yes/no prompts, and a numbered menu for choosing a subdirectory.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `training/low_rank_adaptation.py`      | Runs LoRA supervised fine-tuning with rank 16, alpha 32, and dropout 0.05 on the attention and MLP projection layers. It trains with the configured settings, saves the final adapter, and then evaluates on the test set.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `training/merge.py`                    | Loads the base model, applies a chosen run's LoRA adapter with PEFT, merges the weights, and saves the standalone merged model and tokenizer. It is interactive and asks which run folder to use.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `training/start.sh`                    | Checks for an active virtual environment, downloads the base model with the Hugging Face CLI, verifies the training dependencies and dataset files, optionally starts an MLflow server, runs the LoRA training, and then runs the merge step.                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |

## Contributing

Commits must follow the Conventional Commits format enforced by Commitizen.

See installation instructions on the [project page](https://pypi.org/project/commitizen/).

## Quickstart

**Virtual environment**

It is recommended to use a virtual environment to work on this project. All further instructions assume a virtual environment has been created and activated.

```bash
python3 -m venv ~/path-to-venv; \
  source ~/path-to-venv/bin/activate
```

### Inferencing

#### 1. **Dependencies**

Compile requirements using `uv`, updating unpinned versions, and install compiled requirements containing pinned versions:

```bash
uv pip compile requirements.txt --overrides requirement-overrides.txt --output-file requirements.uv.txt
uv pip sync ./requirements.uv.txt
```

To install pinned versions skip the `compile` step and use the pre-compiled `requirements.uv.txt` located in the repository:

```bash
uv pip sync ./requirements.uv.txt
```

#### 2. **Environment variables**

In the project root, create a `.env` file with the following content

```env
QDRANT_URL="http://localhost:6333"
QDRANT_API_KEY="your-secure-read-and-write-key"
QDRANT_API_KEY_READ_ONLY="your-secure-read-only-key"
OLLAMA_BASE_URL="http://localhost:11434"
OLLAMA_MODEL="qwen3:4b"
OLLAMA_EMBEDDING_MODEL="qwen3-embedding:0.6b"
```

#### 3. **Startup script**

The following startup script automatically executes the routines required to run the application.

```bash
# always inspect shell scripts before running them on your machine
bash src/inferencing/start.sh
# bash src/inferencing/start.sh --trace # enable MLFlow tracing
```

Successful application startup output would look similar to the example presented below.

```plaintext
[ok] Ollama is already installed, skipping installation.
ollama version is 0.40.16
[ok] Model qwen3-embedding:0.6b already exists locally, skipping.
[ok] Model qwen3:1.7b already exists locally, skipping.
[ok] Model qwen3:4b already exists locally, skipping.
NAME                     ID              SIZE      MODIFIED
qwen3-embedding:0.6b     ac6da0dfba84    639 MB    46 hours ago
qwen3:1.7b               8f68893c685c    1.4 GB    46 hours ago
qwen3:4b                 359d7dd4bcda    2.5 GB    2 days ago
[ok] Image 'qdrant/qdrant' already exists locally. Skipping pull.
[i] Starting Qdrant container...
384120eb8ea8b1266e842f5e57efab2eedf60172afb8f90ef02965c585aa4a1e
d498bb9e9f03bcfbde6f27d2801acda82043a4f6d82d10781ab3a019df2b4f24
[i] Qdrant is running with data dir /home/user/qdrant. Waiting for Qdrant...
[i] Qdrant dashboard is available on http://localhost:6333/dashboard
[i] EMBEDDINGS=1 set, creating embeddings...
/home/user/py312-venv/lib/python3.12/site-packages/langchain_qdrant/qdrant.py:921: UserWarning: Api key is used with an insecure connection.
  client = QdrantClient(**client_options)
[i] Qdrant status:
d498bb9e9f03   qdrant/qdrant:latest   "./entrypoint.sh"   27 seconds ago   Up 26 seconds   0.0.0.0:6333-6334->6333-6334/tcp, [::]:6333-6334->6333-6334/tcp   qdrant-rag-app
[i] Qdrant version check:
  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                 Dload  Upload   Total   Spent    Left  Speed
100   112  100   112    0     0   114k      0 --:--:-- --:--:-- --:--:--  109k
{"title":"qdrant - vector search engine","version":"1.20.2","commit":"23065a0bf6857c3e5da45f6c8939cc746cc0580e"}
INFO:     Will watch for changes in these directories: ['/home/user/git/rag/src']
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [47088] using StatReload
INFO:     Started server process [47090]
INFO:     Waiting for application startup.
/home/user/git/rag/src/app.py:190: UserWarning: Api key is used with an insecure connection.
  qdrant_client = QdrantClient(
{'rag-app': VectorParams(size=1024, distance=<Distance.COSINE: 'Cosine'>, hnsw_config=None, quantization_config=None, on_disk=None, memory=None, datatype=None, multivector_config=None)}
--- startup test ---
Question: What operating systems does nx-ng-starter support?
Answer: i don't know the specific operating systems that nx-ng-starter supports based on the provided documents. the documents mention it can build web, mobile (with capacitor), and desktop (with electron) applications, but don't explicitly list supported operating systems
--- startup test ---
StreamableHTTP session manager started
INFO:     Application startup complete.
```

#### 4. **Open in your browser** [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui)

#### 5. **Inspect tracing results**

If tracing was enabled using `-t` or `--trace`, open [http://localhost:5000/](http://localhost:5000/) to inspect traces from the past runs and the current run.

Otherwise, start MLFlow server using the following command to inspect traces from the past runs.

```bash
mlflow server \
  --backend-store-uri sqlite:///"$HOME"/mlflow_artifacts/mlflow.db \
  --default-artifact-root "$HOME"/mlflow_artifacts \
  --host 127.0.0.1 \
  --port 5000
```

### Dataset Forge

#### 1. **Dependencies**

Compile requirements using `uv`, updating unpinned versions, and install compiled requirements containing pinned versions:

```bash
uv pip compile requirements.txt --overrides requirement-overrides.txt --output-file requirements.uv.txt
uv pip sync ./requirements.uv.txt
```

To install pinned versions skip the `compile` step and use the pre-compiled `requirements.uv.txt` located in the repository:

```bash
uv pip sync ./requirements.uv.txt
```

This step depends on [DVC](https://doc.dvc.org). [Install from repository](https://doc.dvc.org/install/linux#install-from-repository) is the recommended way to set it up.

#### 2. Execute the data pipeline stages

**Check DVC status**:

```bash
dvc status
```

Example output:

```plaintext
Data and pipelines are up to date.
```

---

**Print DVC DAG**:

```bash
dvc dag
```

Example output:

```plaintext
      +--------------+
      | fetch_skills |
      +--------------+
         **        **
       **            *
      *               **
+-------+               *
| seeds |             **
+-------+            *
         **        **
           **    **
             *  *
        +----------+
        | generate |
        +----------+
              *
              *
              *
        +----------+
        | validate |
        +----------+
              *
              *
              *
          +-------+
          | split |
          +-------+
```

---

**Fetch skills**:

```bash
dvc repro fetch_skills
```

Verify execution status:

```bash
dvc status fetch_skills
```

Confirm skills exist locally (there must be at least one `*.md` file):

```bash
ls .data/skills/
```

---

**Generate seeds**:

```bash
dvc repro seeds
```

Verify execution status:

```bash
dvc status seeds
```

Confirm seeds exist locally (`seeds.jsonl` is expected to contain 100 lines per skill):

```bash
wc -l .data/seeds/seeds.jsonl
head -n 3 .data/seeds/seeds.jsonl
```

---

**Generate answers**:

```bash
dvc repro generate
```

Verify execution status:

```bash
dvc status generate
```

---

**Validate**:

```bash
dvc repro validate
```

Verify execution status:

```bash
dvc status validate
```

---

**Split**:

```bash
dvc repro split
```

Verify execution status:

```bash
dvc status split
```

---

### Training

`!!! IMPORTANT !!!` [**Training**](#training) depends on [**Dataset Forge**](#dataset-forge) which must be completed first.

#### 1. **Dependencies**

Compile requirements using `uv`, updating unpinned versions, and install compiled requirements containing pinned versions:

```bash
uv pip compile requirements-train.txt --index-strategy unsafe-best-match --overrides requirement-overrides.txt --output-file requirements-train.uv.txt
uv pip sync ./requirements-train.uv.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

To install pinned versions skip the `compile` step and use the pre-compiled `requirements-train.uv.txt` located in the repository:

```bash
uv pip sync ./requirements-train.uv.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

#### 2. **Run training**

```bash
# always inspect shell scripts before running them on your machine
bash src/training/start.sh
# bash src/training/start.sh --trace # enable MLFlow tracing
```

#### 3. **Inspect tracing results**

If tracing was enabled, start MLFlow server using the following command to inspect traces.

```bash
mlflow server \
  --backend-store-uri sqlite:///"$HOME"/mlflow_artifacts/mlflow.db \
  --default-artifact-root "$HOME"/mlflow_artifacts \
  --host 127.0.0.1 \
  --port 5000
```

### Testing

`!!! IMPORTANT !!!` [**Testing**](#testing) depends on [**Training**](#training) which must be completed first.

#### 1. Build the `tritonserver-cpu` container image

```bash
# always inspect shell scripts before running them on your machine
bash ./tools/docker/build.sh tritonserver-cpu development
```

#### 2. Start the `tritonserver-cpu` container

```bash
# always inspect shell scripts before running them on your machine
bash ./tools/triton/start.sh
```

#### 3. Test the `tritonserver-cpu`

##### 3.1 **`infer` endpoint**

```bash
curl -s -X POST localhost:8000/v2/models/qwen3-skills-0.6b/infer \
  -H 'Content-Type: application/json' \
  -d '{"inputs":[{"name":"text_input","shape":[1],"datatype":"BYTES","data":["Say hello in one sentence."]}]}'
```

##### 3.2 **`generate` endpoint**

###### Plain prompt

```bash
curl -X POST localhost:8000/v2/models/qwen3-skills-0.6b/generate \
  -d '{"text_input": "Explain in two sentences what a LoRA adapter is.", "parameters": {"stream": false, "temperature": 0.7, "max_tokens": 150}}'
```

A successful reply confirms that the server loaded the model and can generate text.

###### RAG-style prompt

This sends a question along with retrieved context, and instructs the model to answer only from that context:

```bash
curl -X POST localhost:8000/v2/models/qwen3-skills-0.6b/generate \
  -d '{"text_input": "Answer the question using only the context below. If the context does not contain the answer, say so.\n\nContext:\n- LoRA freezes the original model weights and trains small low-rank matrices that are added to selected layers.\n- Merging a LoRA adapter folds those matrices into the base weights, producing a single standard model.\n\nQuestion: Why would someone merge a LoRA adapter before deployment?\n\nAnswer:", "parameters": {"stream": false, "temperature": 0.2, "max_tokens": 200}}'
```

The lower temperature makes answers more deterministic, which generally suits grounded question answering. In a real pipeline, your retriever would fill in the context block with the relevant passages.

### Containerized RAG application

#### 1. Build the application container

```bash
# always inspect shell scripts before running them on your machine
bash ./tools/docker/build.sh api development
```

#### 2. Run the application

```bash
bash ./tools/docker/run.sh api-development
```
