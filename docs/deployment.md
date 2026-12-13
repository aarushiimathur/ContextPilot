# Deployment

For an internet-accessible React and FastAPI deployment, see [Cloud deployment](cloud-deployment.md).

Run the native application on Windows with Python 3.11, Node 20 or newer, and the existing `contextpilot` Conda environment. Ollama is optional for optimization and required for Gemma generation. Allocate disk space for pretrained weights and the local model. CPU operation is supported. A GPU reduces model latency when Ollama and its drivers support the device. The default containers use CPU PyTorch and the optional Ollama service uses the vendor's default image.

## Native Windows

```powershell
conda activate contextpilot
python -m pip install -e ".[app,ml,tables,dev]"
npm.cmd --prefix frontend ci
powershell -NoProfile -File scripts/dev.ps1
```

The dashboard is at `http://127.0.0.1:5173`, API health at `http://127.0.0.1:8000/health`, and Swagger UI at `http://127.0.0.1:8000/docs`. Use `-Offline` after pretrained models have cached. For separate terminals run `python -m contextpilot.api` from the root and `npm.cmd run dev` from `frontend`. On POSIX use `sh scripts/dev.sh`.

The backend image already installs Tesseract and picks up the PDF and Word libraries through the `app` extra. On Windows the existing OCR adapter uses Tesseract from PATH or its standard installation directory. Configure `CONTEXTPILOT_DOCUMENT_OCR` independently of OCR for standalone images. Set document limits in `.env` and keep the HTTP body limit large enough for the file and multipart overhead.

Start the local Ollama service and install `gemma3:4b` if it is missing. For custom frontend or API ports, pass `-WebPort` and `-ApiPort` or configure the matching Vite proxy and CORS settings.

## Compose

```powershell
docker compose config --quiet
docker compose up --build -d
docker compose ps
```

The frontend is bound to `http://127.0.0.1:8080` by default. Nginx forwards API paths and Swagger UI to the internal backend. The API and Ollama service have no published Compose ports. Cache and state use named volumes. The default backend URL is `http://host.docker.internal:11434`. Configure the host Ollama listener and firewall so the internal backend can reach it.

For a separate Ollama container, set `CONTEXTPILOT_DOCKER_PROVIDER_URL=http://ollama:11434` before startup, then run:

```powershell
docker compose --profile ollama up --build -d
docker compose exec ollama ollama pull gemma3:4b
```

## Operator settings

Copy `.env.example` to `.env` to customize environment defaults. The production-style Compose configuration uses one API worker per state directory, explicit allowed hosts and CORS origins, and loopback port publication. Keep the backend behind private network controls or an authenticated reverse proxy if introducing remote access. This application ships without account authentication. Upload and job records are session-scoped; graceful shutdown removes the session directory, and periodic cleanup removes expired entries. An interrupted process can leave an orphaned session directory under the configured storage location.

Set `CONTEXTPILOT_PROVIDER=disabled` for optimization-only operation. An explicit OpenAI-compatible endpoint uses `CONTEXTPILOT_PROVIDER=openai-compatible` and a base URL including its version path, such as `http://127.0.0.1:1234/v1`. An optional provider credential is read from `CONTEXTPILOT_PROVIDER_KEY`. Only configure an endpoint where uploaded evidence may be sent. Keep secrets outside source control. Swagger UI uses FastAPI's default CDN assets; the OpenAPI JSON remains local.
