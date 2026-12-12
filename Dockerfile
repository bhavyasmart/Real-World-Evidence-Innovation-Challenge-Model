# Locked, offline runtime. Build with network, RUN with --network none (the N3C enclave has no outside access).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-deps -e .
ENTRYPOINT ["rwe"]
# docker run --rm --network none -v $PWD/data:/app/data -v $PWD/reports:/app/reports rwe --study cancer run --sources configs/sources.yaml
