# Edtronaut AI Co-Worker Engine

A prototype AI orchestration layer powering persona-driven NPCs (AI co-workers) inside Edtronaut's job simulations.

## Features
- Persona-driven dialogue with hidden constraints (CEO, CHRO)
- Session memory: conversation history + rapport score
- Director layer: detects when a user is stuck/looping, nudges in-character
- FAISS-backed tool use for grounding responses in a Competency Framework
- Jailbreak / off-topic safety filtering
- Ops logging via n8n → Google Sheets

Full design writeup (architecture, tradeoffs, edge cases): [`report.pdf`](./report.pdf)

## Setup

```bash
export GEMINI_API_KEY="your-api-key-here"
uvicorn main:app --reload
```

API live at `http://localhost:8000`, docs at `/docs`.

## Usage

```bash
curl -X POST "http://localhost:8000/chat" \
     -H "Content-Type: application/json" \
     -d '{"session_id": "demo_01", "persona_id": "chro", "user_message": "Hello, let us review the framework design."}'
```

`persona_id`: `ceo` or `chro`

## Notes

Prototype only — session memory is in-memory (resets on restart), FAISS index rebuilds on startup from a small hardcoded knowledge base. See report for production considerations.