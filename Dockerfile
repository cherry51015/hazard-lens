# Container for the demo (app.py). Used for the Hugging Face Space; works on any server with Docker.
#   docker build -t hazard-lens .
#   docker run -p 7860:7860 hazard-lens      then open http://localhost:7860
FROM python:3.12-slim

# Hugging Face Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    USE_TF=0
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small (no GPU is used at run time)
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the two open-weight search models once, at build time, so the service starts offline
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-base-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"

COPY --chown=user . .

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
