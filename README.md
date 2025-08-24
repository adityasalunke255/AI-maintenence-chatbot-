# AI Maintenance Chatbot

An intelligent chatbot that auto-logs maintenance complaints, extracts structured data, and assigns technicians to resolve issues.

## Architecture

```
User Input → NLU (Rasa) → Backend API → Assignment Engine → Database → Notification
```

## Quick Start

1. **Setup Environment**
   ```bash
   pip install -r requirements.txt
   docker-compose up -d  # PostgreSQL + Redis
   ```

2. **Initialize Backend (this repo layout)**
   ```bash
   # Python 3.10+
   pip install -r requirements.txt
   python backend/best_enhanced_app.py
   # Frontend: open website.html in a web server (e.g., VS Code Live Server)
   ```

3. **New Capabilities (stubs included)**
   - Visual triage endpoint: `POST /vision/analyze`
   - WebAR SOP steps: `GET /webar/sop?machine_id=Machine-1`
   - Logs parser: `POST /logs/parse`
   - Knowledge-base search: `POST /kb/search`
   - Predictive watchlist: `GET /predict/watchlist`
   - Voice-first copilot: Push-to-talk and TTS in `website.html`
   - PWA shell: `manifest.webmanifest` + `sw.js`

4. **Test**
   - Open http://localhost:3000
   - Try: "Machine 5 is overheating right now!"

## Project Structure

```
├── rasa_bot/           # NLU training data and models
├── backend/            # Flask API + assignment logic
├── frontend/           # React chat interface
├── data/              # CSV files (machines, techs, training data)
├── scripts/           # Data initialization and utilities
└── tests/             # Unit and integration tests
```

## MVP Features

- ✅ Free-text complaint parsing
- ✅ Machine ID and problem type extraction
- ✅ Automatic severity classification
- ✅ Rule-based technician assignment
- ✅ Ticket creation and tracking
- ✅ Web chat interface
- ✅ Admin dashboard for ticket management

## Next Phase

- 🔄 ML-based assignment optimization
- 🔄 Multi-channel support (Slack, SMS)
- ✅ Voice input processing (Web Speech API; offline option TBD)
- ✅ Predictive maintenance watchlist (lite stub)
- 🔄 Image/video segmentation (YOLOv8-seg + GroundingDINO integration)
- 🔄 RAG with FAISS/Chroma and nightly summarization
