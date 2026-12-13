FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch TIKTOKEN_CACHE_DIR=/cache/tiktoken \
    CONTEXTPILOT_HOST=0.0.0.0 CONTEXTPILOT_STORAGE_DIR=/state OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 contextpilot \
    && mkdir -p /app /cache /state \
    && chown -R contextpilot:contextpilot /app /cache /state
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu' --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install '.[app,cloud,ml,tables]'
COPY benchmarks/results ./benchmarks/results
USER contextpilot
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -m contextpilot.api.healthcheck
CMD ["python", "-m", "contextpilot.api"]
