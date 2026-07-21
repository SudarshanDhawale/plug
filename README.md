# Trip Planner Agent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Multi-user, multi-turn AI trip-planning agent. Built for learning agentic
architecture (provider abstraction, tool-calling, RAG, isolated memory) —
see `trip_planner_project_plan.md` for the full design rationale behind
every folder below.

## Layout

```
app/
  providers/     LLMProvider + EmbeddingProvider interfaces (5.3, 5.3.1)
                 - openai_provider.py   (Phase 1: real implementation)
                 - echo_provider.py     (dummy — proves the abstraction holds)
  tools/         External tool integrations (flights, weather, currency)
                 each tool = one function + a schema, called by the agent loop
  memory/        Structured facts (SQLite) + episodic memory (Chroma, per-user)
  agent/         The orchestration loop (5.7) — hand-rolled first, no framework
  models/        Pydantic schemas — request/response contracts, itinerary
                 output validation (5.5 constraint enforcement)
  api/           FastAPI routes, auth (JWT), request handling

tests/           Isolation tests live here first (see isolation-testing notes)
knowledge_base/  Static docs for RAG (visa info, travel FAQs) — Milestone 2
data/            SQLite file + local Chroma collections (gitignored)
```

## Status
Scaffolding only — see project plan doc for milestone sequence.
Nothing here is implemented yet; this is the skeleton to build into.

## Config (planned)
```
CHAT_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=...
DATABASE_URL=sqlite:///./data/app.db
CHROMA_PATH=./data/chroma
```
