# Deploy the React dashboard and FastAPI

The local startup instructions are in [Deployment](deployment.md). Use a static Vercel site for the React dashboard and one FastAPI replica behind the provider's HTTPS ingress. Vercel serves the built files. The browser talks directly to the API, which keeps uploaded files, jobs and the optional Gemini key on the backend.

## Hosting and measured capacity

| Platform | Current offering | Fit |
| --- | --- | --- |
| Vercel Hobby | $0 within quotas for a personal project | Selected for the static portfolio frontend. [Vercel pricing and limits](https://vercel.com/docs/limits) |
| Netlify Free | $0 with 300 monthly credits and a hard limit | Static frontend alternative. [Netlify plans](https://docs.netlify.com/manage/accounts-and-billing/billing/billing-for-credit-based-plans/credit-based-pricing-plans/) |
| Hugging Face Docker Space CPU Basic | 2 vCPU, 16 GB RAM, 50 GB nonpersistent disk and $0 hourly hardware cost. New compute Spaces require an eligible plan. Personal PRO is $9/month. | Selected for a private smoke test if the account already has entitlement. Idle sleep can cause cold starts. [Spaces resources](https://huggingface.co/docs/hub/en/spaces-overview) · [PRO](https://huggingface.co/pro) |
| Render Free | 512 MB RAM, 0.1 CPU, ephemeral disk and sleep after 15 minutes idle | Below measured memory. Render's 1 CPU / 2 GB plan is a paid alternative for testing. [Render Free](https://render.com/docs/free) · [Render compute plans](https://render.com/docs/compute-plans) |
| Railway Free | 512 MB RAM, 1 vCPU, $1 monthly resource allowance and idle sleep | Below measured memory. [Railway Free](https://docs.railway.com/pricing/free-plan) |

No evaluated free backend tier without a compute entitlement fits the measured app. An existing Linux server with at least 2 GiB RAM and 2 CPU cores is another candidate for a smoke test. The published limits and Windows measurements establish candidates. Validate the actual hosted container and its memory before accepting public traffic.

The local FastAPI app was profiled with Python 3.11, both original encoders, cached weights, two Torch threads, and no LLM. The synthetic PDF, DOCX, image and CSV used 43,770 input bytes and 45,709 bytes of temporary upload storage. Peak summed process-tree RSS was **846.9 MiB**, startup to readiness was **24.08 s**, and the fixed and adaptive requests took **2.03 s** and **0.81 s**. Adding a scanned PDF gave a **890.2 MiB** peak, **12.36 s** for uploads and extraction, and **2.35 s** and **1.02 s** for the fixed and adaptive requests. Cached DistilBERT initialization measured **0.65–0.77 s** and cached MobileNetV2 **0.14–0.16 s**. Parent process CPU time was **23.81–24.77 s** across the runs. The MobileNet weight download is about **13.6 MiB**. First-time downloads, different PDF contents, Linux runtime behavior, and concurrent ingress can change the figures.

The cached DistilBERT weight file is **253.2 MiB**. Reproduce with `python -m pip install psutil`, `python scripts/profile_cloud.py`, and `python scripts/profile_cloud.py --scanned`. Actual Docker image size requires a running Docker engine. After a build, measure it with `docker image inspect contextpilot-api --format '{{.Size}}'`. The image uses Linux Python 3.11, the pinned CPU wheels, Tesseract, PyMuPDF and python-docx.

## Before publication

Review rights and obligations for project code, encoders and dependencies. PyMuPDF and MuPDF use AGPL or commercial licensing. Review the applicable network-use and redistribution obligations, including source and notices. The repository has no top-level project license. The exact DistilBERT checkpoint's model card lacks a declared license. Verify rights for both checkpoints independently of their libraries' licenses. Publish the reviewed files only after approval. [PyMuPDF license](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright) · [DistilBERT checkpoint](https://huggingface.co/sentence-transformers/multi-qa-distilbert-cos-v1) · [Torchvision weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html)

## Create and connect the services after approval

1. Sign in to Hugging Face. In **Spaces → Create new Space**, choose **Docker**, **CPU Basic**, and restricted visibility for the smoke test. Confirm existing compute entitlement. Use the root `Dockerfile` unchanged and `deploy/cloud/space-readme.md` as the Space's root `README.md` in its deployment checkout. Include `src`, `pyproject.toml`, and the saved benchmark reports. Push only to the approved Space. [Docker Spaces](https://huggingface.co/docs/hub/en/spaces-sdks-docker)
2. Sign in to Vercel and connect the approved GitHub repository from **Add New → Project**. Set **Root Directory** to `frontend` and choose the Vite preset. The build runs `npm ci` and `npm run build`, and serves `dist`. Set `VITE_API_URL` to the actual HTTPS app origin of the Space, without a path. Reserve or choose the intended frontend domain for the API's CORS settings. [Vercel Vite configuration](https://vercel.com/docs/frameworks/frontend/vite)
3. Add the backend variables below in **Space Settings → Variables and secrets**. Replace the host and origin placeholders with the assigned values. Use `/health` as the liveness probe and `/ready` for the API and lazy model status. Keep one worker and one replica. For a different Docker host use the same image, startup command `python -m contextpilot.api`, and the host-assigned `PORT`. Restrict deployment diagnostics and keep access logs disabled where the host supports it.
4. Verify health, a cold and a warm run, memory and temporary disk usage through the restricted deployment. If a private Space requires its platform token at the API ingress, run this first smoke test with an authenticated operator client. Keep that token out of the Vercel bundle. Use the hosting plan's staging controls or an operator-controlled HTTPS staging ingress to test the browser before opening public access. In the dashboard, load the synthetic samples and run optimization. Confirm the extractor handles PDF, DOCX, PNG and CSV, and another browser session cannot retrieve the first session's private resources. Verify the bundled benchmark dashboard. Try Gemini only with a test key and consent after optimization-only checks pass.
5. After public-release approval, set the intended visibility and exact production CORS origin, then repeat the smoke test at the final domains. Record the actual website and API URLs in the README. There are currently no public URLs.

| Backend variable | Recommended first deployment |
| --- | --- |
| `PORT` | `7860` for the Docker Space |
| `CONTEXTPILOT_PUBLIC_MODE` | `true` |
| `CONTEXTPILOT_ALLOWED_HOSTS` | JSON list with the actual API hostname and `127.0.0.1` for health probes |
| `CONTEXTPILOT_CORS_ORIGINS` | JSON list containing the exact frontend HTTPS origin |
| `CONTEXTPILOT_PROVIDER` | `none` |
| `CONTEXTPILOT_INFERENCE_SLOTS`, `CONTEXTPILOT_GENERATION_SLOTS`, `CONTEXTPILOT_JOB_WORKERS` | `1` each |
| `CONTEXTPILOT_MAX_JOBS`, `CONTEXTPILOT_MAX_UPLOADS` | `8` and `48` |
| `CONTEXTPILOT_UPLOAD_LIMIT`, `CONTEXTPILOT_DOCUMENT_FILE_LIMIT`, `CONTEXTPILOT_BODY_LIMIT`, `CONTEXTPILOT_STORAGE_LIMIT` | `6291456`, `6291456`, `7340032`, `67108864` bytes |
| `CONTEXTPILOT_UPLOAD_TTL`, `CONTEXTPILOT_JOB_TTL` | `900` seconds each |
| `CONTEXTPILOT_DOCUMENT_PDF_PAGES`, `CONTEXTPILOT_DOCUMENT_IMAGES`, `CONTEXTPILOT_DOCUMENT_TIMEOUT` | `20`, `8`, `45` seconds for extraction |
| `CONTEXTPILOT_TEXT_BATCH_SIZE`, `CONTEXTPILOT_IMAGE_BATCH_SIZE` | `8` and `4` |
| `CONTEXTPILOT_REQUEST_TIMEOUT`, `CONTEXTPILOT_PROVIDER_TIMEOUT` | `100` and `30` seconds |
| `CONTEXTPILOT_CLIENT_REQUESTS_PER_MINUTE`, `CONTEXTPILOT_GLOBAL_REQUESTS_PER_MINUTE` | `30` and `90` mutation requests |

Mount `/cache` if persistent model caching is available. The Dockerfile stores HF, Torch and tokenizer caches under that directory. Keep `/state` ephemeral in public deployments. Configure proxy IP trust with `CONTEXTPILOT_FORWARDED_ALLOW_IPS` only for the actual ingress addresses. With untrusted forwarded headers, clients behind the same ingress address can share a rate limit.

## Gemini

In Google AI Studio, create a server key in an eligible project and confirm free-tier eligibility and quotas. Set `CONTEXTPILOT_PROVIDER=gemini`, optionally override `CONTEXTPILOT_GEMINI_MODEL`, and add `CONTEXTPILOT_PROVIDER_KEY` and a random `CONTEXTPILOT_DEMO_CODE` of at least 16 characters as backend secrets. Share the access code with approved demo users. Google lists standard free-tier text and image input and output for `gemini-3.5-flash-lite`. The key stays on the API. Optimization remains usable without it. [Model](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite) · [Pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) · [Rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)

For 403 responses, check the exact HTTPS frontend origin, required workspace header, consent and demo code. For 404 results, check upload expiry or a backend restart. For 429 responses, stop retrying and wait before sending more work. For cold startup, check health and wait for the first model imports and downloads. Use a smaller sample if extraction exceeds the time or memory budget. See [Privacy and security](privacy.md) for retention and operating limits.
