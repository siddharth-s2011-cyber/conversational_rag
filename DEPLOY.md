# Free Cloud Deployment Guide (Render + Vercel + Gemini)

This project supports two modes via environment variables:
- **Local mode** (`LLM_PROVIDER=ollama`, `EMBEDDING_PROVIDER=huggingface`, `RERANK_PROVIDER=cross_encoder`)
- **Cloud free-tier mode** (`LLM_PROVIDER=gemini`, `EMBEDDING_PROVIDER=gemini`, `RERANK_PROVIDER=gemini`, using `backend/requirements-prod.txt` so Render stays comfortably under 512 MB RAM without PyTorch)

---

## Step 1: Provision Free Managed Services (5 minutes)

1. **PostgreSQL (Neon — https://neon.tech)**
   - Create a project & copy the Postgres connection string (`postgresql://...sslmode=require`).
   - This stores users, chat sessions, messages, AND LangGraph checkpoints (`PostgresSaver`).

2. **Vector DB (Qdrant Cloud — https://cloud.qdrant.io)**
   - Create a free-tier cluster & generate an API key.
   - Copy **Cluster URL** (`https://xxxx.cloud.qdrant.io:6333`) and **API Key**.

3. **Redis Cache (Upstash — https://upstash.com)**
   - Create a free Redis database & copy the `rediss://default:...@....upstash.io:6379` URL.

4. **Gemini API Key (Google AI Studio — https://aistudio.google.com)**
   - Create a free API key (`GEMINI_API_KEY`).

---

## Step 2: Push Code to GitHub

From the project root:
```powershell
git init
git add .
git commit -m "Full-stack RAG chatbot ready for Render and Vercel"
```
Push to a GitHub repository. (`.gitignore` already excludes `backend/.env`, `backend/models/`, `.venv/`, and `frontend/node_modules/`.)

---

## Step 3: Deploy Backend on Render (https://render.com)

1. Click **New + -> Blueprint** (or **New Web Service**) and connect your GitHub repo.
2. `render.yaml` automatically sets:
   - **Root Directory:** `backend`
   - **Build Command:** `pip install -r requirements-prod.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Providers:** `gemini` (`gemini-3.8-flash` + `gemini-embedding-001`)
3. Fill in the prompt values for:
   - `DATABASE_URL` (Neon URL)
   - `REDIS_URL` (Upstash `rediss://...` URL)
   - `QDRANT_URL` & `QDRANT_API_KEY` (Qdrant Cloud)
   - `GEMINI_API_KEY` (Google AI Studio)
   - `CORS_ORIGINS` (temporarily `*` or come back after Step 4 and set your exact `https://your-app.vercel.app`)
4. Wait for deploy to finish and verify `https://<your-render-service>.onrender.com/api/health` returns `{"status":"ok"}`.

---

## Step 4: Deploy Frontend on Vercel (https://vercel.com)

1. Click **Add New -> Project** and import the same GitHub repo.
2. Set **Root Directory** to `frontend` (Framework Preset: **Vite**).
3. Add Environment Variable:
   - `VITE_API_URL` = `https://<your-render-service>.onrender.com` (no trailing slash).
4. Click **Deploy**.
5. Copy your live Vercel URL (`https://something.vercel.app`) and set `CORS_ORIGINS=https://something.vercel.app` in Render's Environment tab (Render will auto-redeploy).
