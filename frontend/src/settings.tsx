import { BookOpen, ExternalLink, RotateCcw } from 'lucide-react';
import type { Configuration, Model, Options } from './api';
import { apiUrl, defaultOptions } from './api';
import { NumberField, ProfileFields } from './playground';
import { Card, formatBytes, Notice, PageTitle } from './ui';

export function SettingsPage({ options, setOptions, model, setModel, models, config }: {
  options: Options; setOptions: (options: Options) => void; model: string; setModel: (value: string) => void;
  models: Model[]; config?: Configuration;
}) {
  const restore = () => {
    setOptions(config ? {...defaultOptions, strategy: config.default_strategy, token_budget: config.default_token_budget,
      max_images: config.default_image_count, max_image_bytes: config.default_image_bytes} : defaultOptions);
    setModel('');
  };
  return <>
    <PageTitle title="Settings" description="Set defaults for this browser. Changes apply to the next run."
      action={<button className="button secondary" onClick={restore}><RotateCcw size={15} /> Restore defaults</button>} />
    {!options.text_weight && !options.image_weight && <Notice>Set a positive text or image weight before running an optimization.</Notice>}
    <div className="row-pair">
      <Card title="Model and budgets"><ProfileFields options={options} setOptions={setOptions} models={models} model={model} setModel={setModel} /></Card>
      <Card title="Relevance and fusion" description="Adaptive profiles adjust these base thresholds using the query and relevance scores.">
        <div className="field-grid three-fields">
          <NumberField label="Text threshold" min={-1} max={1} step={0.05} value={options.text_threshold} onChange={text_threshold => setOptions({...options, text_threshold})} />
          <NumberField label="Image threshold" min={-1} max={1} step={0.05} value={options.image_threshold} onChange={image_threshold => setOptions({...options, image_threshold})} />
          <NumberField label="Table threshold" min={-1} max={1} step={0.05} value={options.table_threshold} onChange={table_threshold => setOptions({...options, table_threshold})} />
        </div>
        <label className="check-field"><input type="checkbox" checked={options.dynamic_fusion}
          onChange={event => setOptions({...options, dynamic_fusion: event.target.checked})} /> Use query-dependent fusion in adaptive profiles</label>
        <div className="field-grid three-fields">
          <NumberField label="Text weight" min={0} max={10} step={0.1} value={options.text_weight} onChange={text_weight => setOptions({...options, text_weight})} />
          <NumberField label="Image weight" min={0} max={10} step={0.1} value={options.image_weight} onChange={image_weight => setOptions({...options, image_weight})} />
          <NumberField label="Table weight" min={0} max={10} step={0.1} value={options.table_weight} onChange={table_weight => setOptions({...options, table_weight})} />
        </div>
        <small className="model-hint">Manual weights apply in fixed mode or when query-dependent fusion is disabled.</small>
      </Card>
    </div>
    <div className="row-pair">
      <Card title="Advanced compression" description="These options apply to adaptive profiles.">
        <label className="field"><span>Text compression</span><select value={options.text_compression}
          onChange={event => setOptions({...options, text_compression: event.target.value as Options['text_compression']})}>
          <option value="auto">Profile default</option><option value="rules">Rule based</option>
          <option value="extractive">Extractive</option><option value="redundant">Repeated sentence removal</option>
          <option value="local">Opt-in model extraction</option>
        </select></label>
        <label className="check-field"><input type="checkbox" checked={options.photo_max_edge != null}
          onChange={event => setOptions({...options, photo_max_edge: event.target.checked ? 1024 : null})} /> Allow resizing of declared text-free photos</label>
        {options.photo_max_edge != null && <div className="field-grid">
          <NumberField label="Photo maximum edge" min={256} max={2400} value={options.photo_max_edge} onChange={photo_max_edge => setOptions({...options, photo_max_edge})} />
          <NumberField label="JPEG quality" min={1} max={100} value={options.photo_quality} onChange={photo_quality => setOptions({...options, photo_quality})} />
        </div>}
      </Card>
      <Card title="Server limits">
        <div className="key-values">
          <div><span>Provider</span><b>{config?.provider || 'Unavailable'}</b></div>
          <div><span>Model context window</span><b>{config?.model_window.toLocaleString() ?? '—'}</b></div>
          <div><span>Estimated tokens per image</span><b>{config?.estimated_visual_tokens ?? '—'}</b></div>
          <div><span>Upload limit</span><b>{config ? formatBytes(config.upload_limit) : '—'}</b></div>
        </div>
        <a className="text-link" href="#developer"><BookOpen size={15} /> Configuration guide</a>
      </Card>
    </div>
  </>;
}

export function Developer({config}: {config?: Configuration}) {
  return <>
    <PageTitle title="Developer documentation" description="Integrate the same optimizer through HTTP or the in-process Python SDK."
      action={<a href={apiUrl('/docs')} target="_blank" rel="noreferrer" className="button primary">Swagger UI <ExternalLink size={15} /></a>} />
    <div className="row-pair">
      <Card title="HTTP API">
        {config?.public_mode ? <pre className="example-code">{apiUrl('/api/v1/optimize')}</pre> :
        <pre className="example-code">{`curl -X POST http://127.0.0.1:8000/api/v1/optimize \\
  -H 'Content-Type: application/json' \\
  -d '{"query":"Who approved the plan?",\
"context":"Lee approved the plan.",\
"options":{"strategy":"automatic","token_budget":128}}'`}</pre>}
        <p className="subtle">Use <code>POST /api/v1/upload</code> with multipart field <code>file</code>. Attach its ID in <code>uploads</code>. Compare jobs return an ID to poll.
          {config?.public_mode && ' Use the same random UUID in the X-ContextPilot-Session header for uploads, optimization and job polling.'}</p>
      </Card>
      <Card title="Python SDK">
        <pre className="example-code">{`from contextpilot.sdk import HTTPClient

with HTTPClient() as client:
    file = client.upload("ledger.csv")
    result = client.optimize({
        "query": "sum revenue",
        "uploads": [{"id": file["id"]}],
        "options": {"strategy": "automatic"}
    })
    print(result["result"]["selected_tables"])`}</pre>
        <p className="subtle">Use <code>LocalClient</code> with a <code>MultimodalOptimizationRequest</code> for in-process usage.</p>
      </Card>
    </div>
    <Card title="Inputs and configuration">
      <p>Supported input formats {config?.input_formats.join(', ') || 'TXT, Markdown, PNG, JPEG, WebP, CSV, XLSX and JSON records'}.</p>
      <p>Set <code>CONTEXTPILOT_PROVIDER_URL</code> and <code>CONTEXTPILOT_PROVIDER_MODELS</code> in the backend environment. Use the server defaults with local Ollama, or explicitly configure an OpenAI-compatible endpoint. Keep provider credentials on the server.</p>
      <a className="text-link" href="/openapi.json">OpenAPI specification <ExternalLink size={15} /></a>
    </Card>
  </>;
}
