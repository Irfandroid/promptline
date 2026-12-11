FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY prompts ./prompts
COPY evals ./evals
COPY data ./data

EXPOSE 8000
CMD ["uvicorn", "promptline.service:app", "--host", "0.0.0.0", "--port", "8000"]
