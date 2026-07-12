.PHONY: install test lint format typecheck initialize self-play train evaluate training-cycle play ai-vs-ai api charts smoke-test docker-up docker-down

install:
	pip install -r requirements.txt
	pip install -e .

test:
	pytest

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy pawn_passant scripts

initialize:
	python -m scripts.initialize_model

self-play:
	python -m scripts.run_self_play

train:
	python -m scripts.train_model

evaluate:
	python -m scripts.evaluate_models

training-cycle:
	python -m scripts.run_training_cycle

play:
	python -m pawn_passant.gameplay.human_vs_ai

ai-vs-ai:
	python -m pawn_passant.gameplay.ai_vs_ai

api:
	uvicorn pawn_passant.api.main:app --host 0.0.0.0 --port 8000 --reload

charts:
	python -m scripts.generate_charts

smoke-test:
	python -m scripts.smoke_test

docker-up:
	docker compose up --build

docker-down:
	docker compose down
