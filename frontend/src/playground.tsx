import { ArrowRight, BookOpenText, FileText, GitCompareArrows, ImagePlus, LoaderCircle, Play, Plus, ScanLine, Trash2, UploadCloud } from 'lucide-react';
import { useId, useState } from 'react';
import type { ChangeEvent, ReactNode } from 'react';
import type { Attachment, Configuration, Job, Model, Optimization, Options, Strategy, TablePlan } from './api';
import { Card, Empty, EvidenceImage, formatBytes, formatNumber, locationLabel, modalityIcons, Notice, PageTitle, TablePreviewPanel } from './ui';

export type Action = 'optimize' | 'generate' | 'compare';
export const strategies: Record<Strategy, string> = {
  fixed: 'Fixed', automatic: 'Automatic', conservative: 'Conservative', balanced: 'Balanced', aggressive: 'Aggressive',
};

export function NumberField({label, value, min, max, step = 1, onChange, disabled}: {
  label: string; value: number; min: number; max: number; step?: number; onChange: (value: number) => void; disabled?: boolean;
}) {
  function change(event: ChangeEvent<HTMLInputElement>) {
    if (event.target.value !== '' && Number.isFinite(event.target.valueAsNumber)) onChange(event.target.valueAsNumber);
  }
  return <label className="field"><span>{label}</span><input type="number" value={value} min={min} max={max} step={step}
    disabled={disabled} onChange={change} /></label>;
}

export function ProfileFields({ options, setOptions, models, model, setModel, disabled }: {
  options: Options; setOptions: (options: Options) => void; models: Model[]; model: string;
  setModel: (value: string) => void; disabled?: boolean;
}) {
  return <>
    <label className="field"><span>Optimization profile</span><select value={options.strategy} disabled={disabled}
      onChange={event => setOptions({...options, strategy: event.target.value as Strategy})}>
      {Object.entries(strategies).map(([value, label]) => <option value={value} key={value}>{label}</option>)}</select></label>
    <label className="field"><span>Language model</span><select value={model} disabled={disabled} onChange={event => setModel(event.target.value)}>
      <option value="">Server default</option>{models.map(value => <option value={value.id} key={value.id}>
        {value.id}{value.available ? '' : ' (offline)'}</option>)}</select></label>
    <NumberField label="Context token budget" value={options.token_budget} min={1} max={32768} disabled={disabled}
      onChange={token_budget => setOptions({...options, token_budget})} />
    <div className="field-grid">
      <NumberField label="Maximum images" value={options.max_images} min={0} max={12} disabled={disabled}
        onChange={max_images => setOptions({...options, max_images})} />
      <NumberField label="Image byte limit" value={options.max_image_bytes} min={0} max={33554432} disabled={disabled}
        onChange={max_image_bytes => setOptions({...options, max_image_bytes})} />
    </div>
  </>;
}

function TableFields({file, columns, edit, disabled}: {
  file: TablePlan; columns?: string[]; edit: (update: Partial<TablePlan>) => void; disabled: boolean;
}) {
  return <>
      <div className="field-grid"><label className="field"><span>Deterministic aggregate</span>
        <select value={file.aggregate || ''} onChange={event => edit({
          aggregate: event.target.value as Attachment['aggregate'],
          column: file.column || columns?.find(value => value.toLowerCase() === 'revenue') || columns?.[0],
        })} disabled={disabled}><option value="">Infer from query</option><option value="sum">Sum</option>
          <option value="count">Row count</option><option value="mean">Mean</option><option value="min">Minimum</option>
          <option value="max">Maximum</option></select></label>
        {file.aggregate && file.aggregate !== 'count' && <label className="field"><span>Measure column</span>
          <select value={file.column || ''} onChange={event => edit({column: event.target.value})} disabled={disabled}>
            {columns?.map(column => <option key={column}>{column}</option>)}</select></label>}
      </div>
      <div className="field-grid three-fields"><label className="field"><span>Filter column</span><select value={file.filterColumn || ''}
        onChange={event => edit({filterColumn: event.target.value})} disabled={disabled}>
        <option value="">No explicit filter</option>{columns?.map(column => <option key={column}>{column}</option>)}</select></label>
        {file.filterColumn && <><label className="field"><span>Filter operator</span>
          <select value={file.filterOperator || '='} onChange={event => edit({filterOperator: event.target.value as Attachment['filterOperator']})} disabled={disabled}>
            <option value="=">Equals</option><option value=">=">At least</option><option value="<=">At most</option>
            <option value=">">Greater than</option><option value="<">Less than</option><option value="quarter">Quarter</option>
          </select></label>
          <label className="field"><span>Filter value</span><input value={file.filterValue || ''} onChange={event => edit({filterValue: event.target.value})}
            placeholder={file.filterOperator === 'quarter' ? '2025 Q1' : 'Value'} disabled={disabled} /></label></>}
      </div>
  </>;
}

function SourceItem({file, disabled, remove, edit}: {
  file: Attachment; disabled: boolean; remove: () => void; edit: (update: Partial<Attachment>) => void;
}) {
  const Icon = file.kind === 'document' ? (file.preview.format === 'pdf' ? FileText : BookOpenText) : modalityIcons[file.kind];
  return <div className="source">
    <div className="source-top"><span className="source-icon"><Icon size={17} /></span>
      <div><b>{file.filename}</b><small>{formatBytes(file.size)} · {file.kind === 'document' ? file.preview.format?.toUpperCase() : file.kind}</small></div>
      <button type="button" className="icon-button" aria-label={'Remove ' + file.filename} disabled={disabled} onClick={remove}><Trash2 size={16} /></button>
    </div>
    {file.kind === 'image' && file.content_url &&
      <div className="image-input"><EvidenceImage path={file.content_url} alt={file.caption || file.filename} />
        <div><label className="field"><span>Image caption</span><input value={file.caption ?? ''} maxLength={500}
          placeholder="Describe the image for relevance scoring" onChange={event => edit({caption: event.target.value})} disabled={disabled} /></label>
          <label className="check-field"><input type="checkbox" checked={file.text_free_photo || false}
            onChange={event => edit({text_free_photo: event.target.checked})} disabled={disabled} /> Text-free photo</label></div>
      </div>}
    {file.kind === 'table' && <details><summary>Preview submitted table</summary><TablePreviewPanel table={file.preview} />
      <label className="field"><span>Table name</span><input value={file.table_id ?? file.preview.table_id ?? ''} maxLength={80}
        onChange={event => edit({table_id: event.target.value})} disabled={disabled} /></label>
      <TableFields file={file} columns={file.preview.columns} edit={edit} disabled={disabled} />
    </details>}
    {file.kind === 'document' && <>
      <p className="subtle source-hint"><span className="tag success">{file.preview.status === 'extracted' ? 'Extracted' : 'Uploaded'}</span>
        {file.preview.page_count != null && <span>{file.preview.page_count} pages · </span>}
        <span>{file.preview.text_count} text blocks · {file.preview.image_count} images · {file.preview.table_count} tables</span>
      </p>
      {file.preview.warnings?.map(warning => <Notice key={warning}>{warning}</Notice>)}
      {file.preview.text && <details><summary>Preview extracted text</summary><pre>{file.preview.text}</pre></details>}
      {file.preview.tables?.map(table => <details key={table.table_id}><summary>
        Extracted table {table.location?.table ?? ''}{table.location?.page ? ' · Page ' + table.location.page : ''}
      </summary><p className="subtle">{locationLabel(table.location || {})}</p><TablePreviewPanel table={table} />
        <TableFields file={file.documentPlans?.[table.table_id] || {}} columns={table.columns} disabled={disabled}
          edit={update => edit({documentPlans: {...file.documentPlans,
            [table.table_id]: {...file.documentPlans?.[table.table_id], ...update}}})} />
      </details>)}
    </>}
    {file.kind === 'text' && file.preview.text && <details><summary>Preview text</summary><pre>{file.preview.text}</pre></details>}
  </div>;
}

export function Playground({
  files, query, setQuery, context, setContext, options, setOptions, models, model, setModel, config,
  uploading, busy, upload, remove, edit, run, error, result, job, cancel,
  consent, setConsent, demoCode, setDemoCode, loadDemo, uploadProgress,
}: {
  files: Attachment[]; query: string; setQuery: (value: string) => void; context: string; setContext: (value: string) => void;
  options: Options; setOptions: (options: Options) => void; models: Model[]; model: string; setModel: (value: string) => void;
  config?: Configuration; uploading: boolean; busy: Action | null; upload: (files: File[]) => void;
  remove: (id: string) => void; edit: (id: string, update: Partial<Attachment>) => void;
  run: (action: Action) => void; error?: string; result?: Optimization; job?: Job; cancel: () => void;
  consent?: boolean; setConsent?: (value: boolean) => void; demoCode?: string; setDemoCode?: (value: string) => void;
  loadDemo?: () => void; uploadProgress?: string;
}) {
  const picker = useId();
  const [dragging, setDragging] = useState(false);
  const disabled = Boolean(busy) || uploading;
  const valid = query.trim() && (context.trim() || files.length > 0) && options.token_budget >= 1
    && options.token_budget <= 32768 && options.max_images >= 0 && options.max_images <= 12
    && options.max_image_bytes >= 0 && options.max_image_bytes <= 33554432;
  const activeModel = model ? models.find(value => value.id === model) : models[0];
  const actions: Array<{id: Action; label: string; icon: ReactNode}> = [
    {id: 'optimize', label: 'Optimize context', icon: <ScanLine size={16} />},
    {id: 'generate', label: 'Optimize & generate', icon: <Play size={16} />},
    {id: 'compare', label: 'Compare baseline', icon: <GitCompareArrows size={16} />},
  ];
  return <>
    <PageTitle title="Query Playground" description="Assemble evidence, set a budget, and run ContextPilot."
      action={loadDemo && <button type="button" className="button secondary" disabled={disabled || files.length > 0}
        onClick={loadDemo}>Load sample evidence</button>} />
    {config?.public_mode && <p className="subtle">Demo uploads and job results expire after {Math.ceil(config.upload_ttl_seconds / 60)} minutes.
      Use synthetic or non-sensitive evidence. Gemini receives evidence only after you consent.</p>}
    {error && <Notice>{error}</Notice>}
    <div className="play-layout">
      <div className="stack">
        <Card title="Query and context" description="Ask a question and supply the evidence the model should use.">
          <label className="field"><span>Query</span><textarea rows={3} maxLength={4000} value={query} disabled={disabled}
            onChange={event => setQuery(event.target.value)} placeholder="What does the Q1 ledger show, and how does it relate to the chart?" /></label>
          <label className="field"><span>Raw text <small>Optional</small></span><textarea rows={6} value={context} maxLength={config?.public_mode ? 24000 : 250000} disabled={disabled}
            onChange={event => setContext(event.target.value)} placeholder="Paste notes, excerpts, or supporting context here." /></label>
        </Card>
        <Card title="Attachments" description="Upload evidence files and review their contents before optimizing."
          action={<span className="counter-pill">{files.length} attached</span>}>
          <input className="hidden-input" id={picker} type="file" multiple disabled={disabled} aria-label="Upload evidence files"
            accept=".txt,.md,.markdown,.png,.jpg,.jpeg,.webp,.csv,.xlsx,.json,.pdf,.docx"
            onChange={event => {upload(Array.from(event.currentTarget.files ?? [])); event.currentTarget.value = '';}} />
          <label htmlFor={picker} className={'drop-zone ' + (dragging ? 'dragging' : '')}
            onDragOver={event => {event.preventDefault(); if (!disabled) setDragging(true);}}
            onDragLeave={() => setDragging(false)}
            onDrop={event => {event.preventDefault(); setDragging(false); if (!disabled) upload(Array.from(event.dataTransfer.files));}}>
            {uploading ? <LoaderCircle size={24} className="spin" /> : <UploadCloud size={24} />}
            <strong>{uploading ? 'Uploading and extracting evidence…' : 'Drop files here or browse'}</strong>
            {uploadProgress && <small role="status">{uploadProgress}</small>}
            <small>TXT, Markdown, images, CSV, XLSX, JSON, PDF and DOCX{config ? ' · ' + formatBytes(config.upload_limit) + ' standard file limit' : ''}</small>
          </label>
          {files.length ? <div className="source-list">{files.map(file => <SourceItem file={file} disabled={disabled}
            key={file.id} remove={() => remove(file.id)} edit={update => edit(file.id, update)} />)}</div>
            : <p className="source-hint"><ImagePlus size={15} /> Image and table previews appear here.</p>}
        </Card>
      </div>
      <div className="stack">
        <Card title="Run settings" description="Choose the strategy and evidence limits.">
          <ProfileFields options={options} setOptions={setOptions} models={models} model={model} setModel={setModel} disabled={disabled} />
          {config?.external_consent_required && <label>
            <input type="checkbox" checked={consent ?? false} disabled={disabled} onChange={e => setConsent?.(e.target.checked)} />
            Allow Gemini to receive my query and optimized evidence. Comparison also sends the raw evidence. Google may use free-tier submissions to improve its products.
          </label>}
          {config?.generation_access_code && <label className="field"><span>Generation access code</span>
            <input type="password" autoComplete="off" value={demoCode ?? ''} disabled={disabled}
              onChange={e => setDemoCode?.(e.target.value)} /></label>}
          <div className="run-actions">{actions.map(({id, label, icon}) =>
            <button className={'button ' + (id === 'optimize' ? 'primary' : 'secondary')}
              key={id} disabled={disabled || !valid || (id !== 'optimize' &&
                ((config?.public_mode && !activeModel?.available) ||
                (config?.external_consent_required && !consent) || (config?.generation_access_code && !demoCode)))}
              onClick={() => run(id)}>
              {busy === id ? <LoaderCircle size={16} className="spin" /> : icon}{label}</button>)}</div>
          {activeModel?.available !== true && <small className="model-hint">No online model detected. You can still optimize context.</small>}
          {busy && <p className="run-progress" role="status">{job?.progress || (busy === 'optimize' ? 'Optimizing evidence…' : 'Preparing the model workflow…')}</p>}
          {busy === 'compare' && job && <button className="button secondary compact" onClick={cancel}>Cancel comparison</button>}
        </Card>
        <Card title="Latest result" className="latest-result">
          {result ? <>
            <div className="result-line"><strong>{formatNumber(result.metrics.optimized_context_tokens)}</strong><span>optimized context tokens</span></div>
            {result.generation?.error && <Notice>{result.generation.error.message}</Notice>}
            {result.generation?.answer && <div className="mini-answer">{result.generation.answer}</div>}
            <div className="button-row"><a className="button secondary compact" href="#explorer">Explore result <ArrowRight size={15} /></a>
              <a className="button secondary compact" href="#analytics">Analytics</a></div>
          </> : <Empty text="Your latest run will appear here." action={<span className="subtle"><Plus size={14} /> Add text or upload evidence to begin</span>} />}
        </Card>
      </div>
    </div>
  </>;
}
