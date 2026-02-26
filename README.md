# Adaptive Handwriting OCR (Web MVP)

A FastAPI-based starter app for personalized OCR that learns from your corrections.

## Features
- Google OAuth login (or demo login fallback).
- Upload handwriting images from laptop/phone (camera capture enabled on mobile).
- Queue Google Photos links (placeholder endpoint for full Photos API ingestion).
- OCR extraction with confidence scoring (`pytesseract` backend).
- Active-learning review queue: prioritizes most uncertain pages for correction.
- Play mode: view image, hear/read recognized text, then type or speak corrections.
- Personalized tuning loop: corrections update your user lexicon and future OCR text bias.
- Full-text search across recognized/tuned text with quick image links.
- One-click model export: download corrections + lexicon as JSON.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GOOGLE_CLIENT_ID="..."
export GOOGLE_CLIENT_SECRET="..."
export SECRET_KEY="dev-secret"
uvicorn app.main:app --reload
```

Then open `http://localhost:8000`.

## Important notes
- `pytesseract` requires Tesseract OCR binaries installed in the environment.
- Google Photos import is currently a queue stub that stores remote links; you can later replace it with direct API pull + background OCR workers.
- The export file is intended as an initial portable personalization bundle. You can wire this into a trainable handwriting model (e.g., TrOCR fine-tuning pipeline) in a subsequent phase.

## Suggested next upgrades
1. Replace local OCR with cloud/document AI + user-specific adapter model.
2. Add async jobs (RQ/Celery) for PDF splitting, Google album ingestion, and OCR batching.
3. Versioned model registry so each export maps to a trainable checkpoint.
4. Add page-neighborhood browsing (prev/next by source document sequence).
