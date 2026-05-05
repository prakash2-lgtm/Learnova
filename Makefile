# LearnovaX monorepo — convenience targets.
# Pure `make` — no extras required.

.PHONY: help install install-backend install-frontend dev-backend dev-frontend test clean

help:
	@echo "LearnovaX monorepo targets:"
	@echo "  make install         Install both backend and frontend deps"
	@echo "  make dev-backend     Start FastAPI on :8000"
	@echo "  make dev-frontend    Start Next.js on :3000"
	@echo "  make test            Run backend pytest suite"
	@echo "  make clean           Remove caches and build artifacts"

install: install-backend install-frontend

install-backend:
	cd backend && python -m pip install -r requirements.txt

install-frontend:
	cd frontend && npm install

dev-backend:
	cd backend && python -m uvicorn learnovax.api:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

test:
	cd backend && python -m pytest tests/ --ignore=tests/test_graph.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .next -exec rm -rf {} +
	find . -type d -name node_modules -exec rm -rf {} +
	rm -f backend/agent_activity.log
