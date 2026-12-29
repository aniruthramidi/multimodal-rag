# Multimodal RAG is a CLI, not a web service. Run it as a one-off job:
#   docker build -t multimodal-rag .
#   docker run --rm -e OPENAI_API_KEY=... -v "$PWD/data:/app/data" \
#     multimodal-rag --file data/sample_docs/annual_report.pdf --query "What was Q4 revenue?"
# Without OPENAI_API_KEY it runs fully offline (extractive cited answers).
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY main.py pyproject.toml README.md ./
COPY src/ ./src/
COPY data/sample_docs/ ./data/sample_docs/
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
