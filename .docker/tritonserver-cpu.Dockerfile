FROM nvcr.io/nvidia/tritonserver:26.11-py3

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir transformers accelerate
