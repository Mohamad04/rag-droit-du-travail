FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=0 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data ./data
COPY web ./web

RUN python src/build_index.py && python -c "import search"
ENV HF_HUB_OFFLINE=1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080"]