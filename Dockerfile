# docker build --secret id=hf_token,src=$HOME/.hf_token -t kidney-ai .
# docker run --gpus all -v /slides:/slides:ro -v /results:/results kidney-ai --input /slides --output /results
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends openslide-tools libopenslide0 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
RUN pip install --no-cache-dir -e . --no-deps
# Bake model weights in so the run needs no internet (NIH runs us on its own machines).
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN="$(cat /run/secrets/hf_token 2>/dev/null || true)" python scripts/download_weights.py --out /models
ENV KIDNEY_AI_CONFIG=/app/configs/docker.yaml HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8
ENTRYPOINT ["kidney-ai"]
