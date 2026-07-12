FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
COPY pawn_passant/ pawn_passant/
COPY scripts/ scripts/

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e .

RUN mkdir -p models/best models/candidates models/archive \
    data/replay_buffers data/metrics data/sample_games

EXPOSE 8000

CMD ["uvicorn", "pawn_passant.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
