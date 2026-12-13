# Deploy ContextPilot on Streamlit Community Cloud

The Streamlit application runs the existing Python optimizer directly with DistilBERT, MobileNetV2 and Tesseract. The React dashboard, FastAPI and SDK can also run locally. [Native React and FastAPI startup](deployment.md)

## Local startup on Windows

```powershell
conda activate contextpilot
python -m pip install -e ".[streamlit,ml,tables]"
$env:CP_STREAMLIT_LOCAL = "1"
$env:OMP_NUM_THREADS = "2"
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open the dashboard and select **Local Ollama** in Settings to generate with your local `gemma3:4b` installation. Use `CP_OLLAMA_MODEL` or `CP_OLLAMA_URL` for another configured model or loopback address. On Windows, install Tesseract or add it to PATH to extract scanned text. For a prewarmed machine, `HF_HUB_OFFLINE=1` lets Transformers use its downloaded weights. [Local dashboard](http://127.0.0.1:8501)

## Resource requirements

Community Cloud builds on Debian. The root `requirements.txt` pins Streamlit and uses direct CPU-only PyTorch and torchvision wheels. The remaining dependencies resolve from PyPI by default. The entry point resolves samples and reports relative to the checkout even after a normal wheel installation. `packages.txt` installs Tesseract and the OpenMP runtime. Allow the initial downloads of the encoders and tokenizer. The cached DistilBERT checkpoint is approximately 253 MiB and the MobileNetV2 weight file is approximately 14 MiB. [Community Cloud environment](https://docs.streamlit.io/deploy/streamlit-community-cloud/status) · [Torch CPU wheels](https://download.pytorch.org/whl/cpu/torch/) · [Torchvision CPU wheels](https://download.pytorch.org/whl/cpu/torchvision/)

Streamlit's current documentation labels its published figures as approximate figures from February 2024. It lists 690 MB to 2.7 GB RAM and 0.078 to 2 CPU cores. Check the allocation displayed under **Workspace Settings → Limits** and verify the app on that allocation. The platform hibernates inactive apps. Cold starts can include package imports and model downloads. [Published limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-resources-and-limits) · [Workspace limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-account/workspace-settings)

In the Windows Edge smoke test with both cached encoders and no LLM, the live Streamlit server and its children peaked at **880.5 MiB** for PDF, DOCX, PNG and CSV, and **1,228.7 MiB** when the same run added a scanned PDF and checked its Tesseract text. The initial health endpoint responded within **3.36–5.75 s**. The workload peaks fit inside the published upper bound and exceed the published lower bound. The Windows package wheel loaded the saved benchmark reports in a non-editable install. A deployed Linux runtime and its actual allocation still require a restricted smoke test.

In the local Ollama run without the scanned PDF, the Streamlit process tree peaked at **950.5 MiB**, excluding the Ollama process. Ollama reported **890 raw prompt tokens** and **646 optimized prompt tokens** for the mixed evidence query.

To repeat the Windows server-process-tree measurements with cached models, install the frontend test dependencies, install `psutil`, then run:

```powershell
npm.cmd --prefix frontend ci
python -m pip install psutil
$env:HF_HUB_OFFLINE = "1"
python scripts/profile_streamlit.py
python scripts/profile_streamlit.py --scanned
python scripts/profile_streamlit.py --live
```

The last command adds the optional local Ollama comparison and needs a working Ollama server. The profile samples Streamlit and its child processes including the document workers. It excludes Edge and the independently running Ollama server. Summed RSS can count shared pages multiple times. Local results do not establish capacity on Streamlit's host.

## Deploy after approval

1. Resolve the license items below. With permission to publish, review and commit the deployment branch, including the optimizer source, sample data and saved benchmarks. Use an approved GitHub repository with admin access. If the repository is new, create it without starter files and configure `origin` with its GitHub URL. Verify the destination, push the deployment branch, and merge the reviewed changes into `main`. Leave `.streamlit/secrets.toml`, uploaded material, model caches and logs out of Git.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account with repository admin access. For a private repository, allow the private repository connection when requested. [GitHub connection instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account)
3. Choose **Create app** and select the repository, branch `main`, and main file `streamlit_app.py`. Under **Advanced settings**, select Python **3.11** and paste the server secrets below. Start with restricted viewer visibility and an access code. [Create and configure an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
4. Click **Deploy**. In the assigned URL, wait for startup and enter the access code. Load **Report, memo, chart and ledger** in Query Playground. Inspect the inputs, run fixed and automatic profiles, confirm retained evidence and exports, and open the benchmark page. Repeat with a scanned PDF. Check Cloud diagnostics for cold-start failures, resource warnings and OCR errors.
5. After a successful restricted smoke test, change viewer visibility to public. Enable password-free optimization with `CP_STREAMLIT_PUBLIC_OPTIMIZATION = true`. To offer password-free Gemini generation and comparison, also enable `CP_STREAMLIT_PUBLIC_GEMINI = true` and configure the server key. Reopen the published URL in a private browser window and repeat the mixed-upload smoke test.

Store these values in **Advanced settings → Secrets** or the app's secrets panel. For environment-variable configuration, the same names apply. Keep `CP_STREAMLIT_LOCAL` unset in Community Cloud.

```toml
CP_STREAMLIT_ACCESS_CODE = "replace-with-a-long-random-code"
CP_GEMINI_MODEL = "gemini-3.1-flash-lite"
# CP_GEMINI_API_KEY = "operator key from an eligible project"
# CP_STREAMLIT_PUBLIC_OPTIMIZATION = true
# CP_STREAMLIT_PUBLIC_GEMINI = true
```

The public optimization flag removes the app access-code screen. When the public Gemini flag is also enabled and the operator configures a server key in Streamlit Secrets, the public workspace selects Gemini automatically. Visitors can still use Optimize context without consent or a Gemini request. Optimize & generate and Compare baseline prompt for consent if the visitor has yet to check the box in Query Playground. Changing the evidence or query clears consent. Compare also sends raw evidence. In AI Studio, create a key in an eligible free-tier project and check its quota. Google may use free-tier content to improve its products. Keep billing disabled and use synthetic inputs for hosted smoke tests. [Streamlit secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) · [Gemini model](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite) · [Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite) · [Google terms](https://ai.google.dev/gemini-api/terms)

To check a key from a trusted terminal, run `python scripts/check_gemini.py` and enter the same key at the hidden prompt. The script calls ListModels and shows only models that support `generateContent`. Add `--generate` to send one synthetic request with `gemini-3.1-flash-lite`, or select another listed model with `--model`. ListModels reports capabilities and visibility. Check project-specific free-tier eligibility and quota in Google AI Studio. Existing Streamlit secrets override the updated default, so change `CP_GEMINI_MODEL` in the cloud settings to switch models. [ListModels](https://aistudio.google.com/api-reference/models)

Public Gemini reserves one provider call for generation and two for comparison. Each browser session has up to two calls per rolling minute and six per rolling 24 hours. The application process shares a limit of four per minute and 24 per 24 hours, and runs one workspace operation at a time. Public Gemini requests use at most an estimated 8,192-token model window and a 256-token output cap. A provider quota response pauses Gemini for 60 seconds and skips further calls in that comparison. Optimization remains available. Shared counters reset on process restart, while session counters reset with a fresh browser session. Keep Google project quotas and its free-tier billing setting as the provider-side boundary.

## Privacy and licensing

The app accepts eight files and up to 12 MiB in total per operation, then applies extraction, image, text, table and model budgets. The process runs one operation at a time and enforces session and process-wide rate limits. It cleans each operation's private temporary directory on completion. User uploads, previews and results live in the browser session and clear after 15 minutes of inactivity while connected. Evidence previews and downloads are scoped to that session. The process cache stores the model pool and counters. Use synthetic inputs on a public deployment. If the actual free allocation is insufficient, stop the rollout and review options with the project owner before changing hosting or models.

PyMuPDF and MuPDF are available under AGPL and commercial terms. Resolve source and notice obligations for networking and redistribution before release. The repository has no top-level project license, and the exact DistilBERT checkpoint's model card omits a declared license. Review the project and both model weights separately from the library licenses. [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright) · [DistilBERT model card](https://huggingface.co/sentence-transformers/multi-qa-distilbert-cos-v1) · [MobileNetV2 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html)

### Release review

The candidate branch contains a synthetic Meridian PDF and DOCX in two locations. Both pairs match byte for byte, and the documents contain no embedded files. A credential-pattern scan of the candidate files and existing branch history found a synthetic credential-shaped URL in a frontend test and no apparent live credentials. Git ignores local environment files, Streamlit secrets, runtime state, and model caches. Repeat the scan against the staged files after any release edits.

Release clearance is pending. The project owner needs to confirm publication rights and decide how to satisfy PyMuPDF/MuPDF's applicable license and source obligations. The exact DistilBERT checkpoint has an unanswered license request, and Torchvision notes that pretrained weights may have separate terms. Verify permission for the configured DistilBERT checkpoint and MobileNetV2 weights before deploying them. [DistilBERT licensing discussion](https://huggingface.co/sentence-transformers/multi-qa-distilbert-cos-v1/discussions/3) · [Torchvision weights terms](https://docs.pytorch.org/vision/main/models.html#general-information-on-pre-trained-weights)
