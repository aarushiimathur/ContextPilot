import { BarChart3, BookOpen, ChevronRight, FlaskConical, Gauge, Layers3, Menu, ScanLine, Settings, Workflow, X } from 'lucide-react';
import { lazy, Suspense, useEffect, useState } from 'react';
import { api, defaultOptions, message, post } from './api';
import type { Attachment, BenchmarkEntry, BenchmarkReport, Comparison, Configuration, Job, Model, Optimization, Options, TablePlan } from './api';
import { Overview } from './overview';
import { Playground } from './playground';
import type { Action } from './playground';
import { Developer, SettingsPage } from './settings';

const Benchmarks = lazy(async () => ({default: (await import('./benchmarks')).Benchmarks}));
const Analytics = lazy(async () => ({default: (await import('./results')).Analytics}));
const Explorer = lazy(async () => ({default: (await import('./results')).Explorer}));

const navigation = [
  {id:'overview', label:'Overview', icon:Gauge},
  {id:'playground', label:'Query Playground', icon:ScanLine},
  {id:'explorer', label:'Optimization Explorer', icon:Workflow},
  {id:'analytics', label:'Analytics', icon:BarChart3},
  {id:'benchmarks', label:'Benchmarks', icon:FlaskConical},
  {id:'settings', label:'Settings', icon:Settings},
  {id:'developer', label:'Developer Docs', icon:BookOpen},
] as const;
type Page = typeof navigation[number]['id'];

function currentPage(): Page {
  const path = window.location.hash.slice(1);
  return navigation.find(item => item.id === path)?.id ?? 'overview';
}

function saved() {
  try {
    const data = window.localStorage.getItem('contextpilot.preferences.v1');
    return data ? JSON.parse(data) as {options?: Partial<Options>; model?: string} : null;
  } catch {
    return null;
  }
}

function tableRequest([table, plan]: [string, TablePlan]) {
  const value = plan.filterValue?.trim();
  if (!table || !(plan.aggregate || (plan.filterColumn && value))) return [];
  return [[table, {
    aggregation: plan.aggregate ? {operation: plan.aggregate, column: plan.aggregate === 'count' ? null : plan.column} : null,
    filters: plan.filterColumn && value ? [{column: plan.filterColumn, op: plan.filterOperator || '=', value}] : [],
  }]] as const;
}

export function App() {
  const [preferences] = useState(saved);
  const [page, setPage] = useState(currentPage);
  const [mobile, setMobile] = useState(false);
  const [online, setOnline] = useState(false);
  const [engine, setEngine] = useState('starting');
  const [models, setModels] = useState<Model[]>([]);
  const [config, setConfig] = useState<Configuration>();
  const [catalog, setCatalog] = useState<BenchmarkEntry[]>([]);
  const [report, setReport] = useState<BenchmarkReport>();
  const [options, setOptions] = useState({...defaultOptions, ...preferences?.options});
  const [model, setModel] = useState(preferences?.model ?? '');
  const [query, setQuery] = useState('');
  const [context, setContext] = useState('');
  const [files, setFiles] = useState<Attachment[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<string>();
  const [consent, setConsent] = useState(false);
  const [demoCode, setDemoCode] = useState('');
  const [busy, setBusy] = useState<Action | null>(null);
  const [error, setError] = useState<string>();
  const [result, setResult] = useState<Optimization>();
  const [comparison, setComparison] = useState<Comparison>();
  const [job, setJob] = useState<Job>();

  useEffect(() => {
    const onNavigate = () => {
      setPage(currentPage());
      setMobile(false);
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', onNavigate);
    return () => window.removeEventListener('hashchange', onNavigate);
  }, []);

  useEffect(() => {
    let active = true;
    async function connect() {
      const [health, modelList, server, benchmarks] = await Promise.allSettled([
        api<{status: string; engine: string}>('/health'), api<Model[]>('/api/v1/models'),
        api<Configuration>('/api/v1/config'), api<BenchmarkEntry[]>('/api/v1/benchmarks'),
      ]);
      if (!active) return;
      setOnline(health.status === 'fulfilled' && health.value.status === 'ok');
      setEngine(health.status === 'fulfilled' ? health.value.engine : 'starting');
      if (modelList.status === 'fulfilled') {
        setModels(modelList.value);
        setModel(current => modelList.value.some(item => item.id === current) ? current : '');
      }
      if (server.status === 'fulfilled') {
        const settings = server.value;
        setConfig(settings);
        if (!preferences?.options) setOptions({
          ...defaultOptions, strategy: settings.default_strategy, token_budget: settings.default_token_budget,
          max_images: settings.default_image_count, max_image_bytes: settings.default_image_bytes,
        });
      }
      if (benchmarks.status === 'fulfilled') {
        setCatalog(benchmarks.value);
        if (benchmarks.value.some(entry => entry.id === 'adaptive_fast')) {
          api<BenchmarkReport>('/api/v1/benchmarks/adaptive_fast')
            .then(data => {if (active) setReport(data);}).catch(() => {});
        }
      }
    }
    void connect();
    const refresh = window.setInterval(async () => {
      const [health, modelList] = await Promise.allSettled([
        api<{status: string; engine: string}>('/health'), api<Model[]>('/api/v1/models'),
      ]);
      if (!active) return;
      setOnline(health.status === 'fulfilled' && health.value.status === 'ok');
      setEngine(health.status === 'fulfilled' ? health.value.engine : 'starting');
      setModels(modelList.status === 'fulfilled' ? modelList.value : []);
      if (!online && health.status === 'fulfilled') void connect();
    }, 30_000);
    return () => {active = false; window.clearInterval(refresh);};
  }, [preferences, online]);

  useEffect(() => {
    try {
      window.localStorage.setItem('contextpilot.preferences.v1', JSON.stringify({options, model}));
    } catch { /* Renderer may have storage disabled. */ }
  }, [options, model]);

  async function addFiles(incoming: File[]) {
    if (!incoming.length || uploading || busy) return;
    setError(undefined);
    const maximum = config?.public_mode ? 8 : 24;
    if (incoming.length + files.length > maximum) {
      setError('Attach at most ' + maximum + ' files per request.');
      return;
    }
    setConsent(false);
    setUploading(true);
    const errors: string[] = [];
    try {
      for (const [index, file] of incoming.entries()) {
        setUploadProgress('Processing file ' + (index + 1) + ' of ' + incoming.length);
        const limit = /\.(pdf|docx)$/i.test(file.name) ? config?.document_file_limit ?? config?.upload_limit : config?.upload_limit;
        if (limit && file.size > limit) {
          errors.push(file.name + ' exceeds the upload limit.');
          continue;
        }
        const data = new FormData();
        data.set('file', file);
        try {
          const stored = await api<Attachment>('/api/v1/upload', {method:'POST', body:data});
          setFiles(current => [...current, stored]);
        } catch (failure) {
          errors.push(file.name + ' — ' + message(failure));
        }
      }
    } finally {
      setUploading(false);
      setUploadProgress(undefined);
      if (errors.length) setError(errors.join(' '));
    }
  }

  async function loadDemo() {
    try {
      setQuery('What codename does the report record, and which accounting basis does the memo confirm?');
      setContext('The attached materials are synthetic. Cite the source for each fact.');
      const names = ['revenue.png', 'ledger.csv', 'meridian_report.pdf', 'meridian_memo.docx'];
      const samples = await Promise.all(names.map(async name => {
        const response = await fetch(import.meta.env.BASE_URL + 'demo/' + name);
        if (!response.ok) throw new Error('The sample files could not be loaded.');
        return new File([await response.blob()], name);
      }));
      await addFiles(samples);
    } catch (failure) {
      setError(message(failure));
    }
  }

  async function removeFile(id: string) {
    setConsent(false);
    setError(undefined);
    try {
      await api('/api/v1/uploads/' + id, {method: 'DELETE'});
      setFiles(current => current.filter(file => file.id !== id));
    } catch (failure) {
      setError(message(failure));
    }
  }

  async function run(action: Action) {
    if (busy || uploading) return;
    setError(undefined);
    setBusy(action);
    setJob(undefined);
    const payload = {
      query: query.trim(), context, options, model: model || null,
      ...(config?.external_consent_required ? {external_llm_consent: consent} : {}),
      uploads: files.map(({id, caption, table_id, text_free_photo}) => ({
        id, caption: caption?.trim() || '', table_id: table_id?.trim() || null, text_free_photo: text_free_photo || false,
      })),
      table_queries: Object.fromEntries(files.flatMap(file => {
        if (file.kind === 'document') return Object.entries(file.documentPlans || {}).flatMap(tableRequest);
        if (file.kind === 'table') return tableRequest([file.table_id?.trim() || file.preview.table_id || '', file]);
        return [];
      })),
    };
    try {
      if (action === 'compare') {
        let state = await post<Job>('/api/v1/compare', payload, demoCode);
        setJob(state);
        const deadline = Date.now() + (config?.public_mode ? 120_000 : 660_000);
        while (state.state === 'queued' || state.state === 'running') {
          if (Date.now() >= deadline) throw new Error('The comparison is still processing. Try a smaller request.');
          await new Promise(resolve => window.setTimeout(resolve, config?.public_mode ? 1600 : 850));
          state = await api<Job>('/api/v1/jobs/' + state.id);
          setJob(state);
        }
        if (state.state === 'succeeded' && state.result) {
          setComparison(state.result);
          setResult(state.result.optimized);
        } else {
          setError(state.error?.message || state.progress);
        }
      } else {
        setResult(await post<Optimization>('/api/v1/' + action, payload, action === 'generate' ? demoCode : undefined));
        setComparison(undefined);
      }
    } catch (failure) {
      setError(message(failure));
    } finally {
      setBusy(null);
    }
  }

  const active = navigation.find(item => item.id === page) ?? navigation[0];
  const available = (model ? models.find(item => item.id === model) : models[0])?.available === true;
  return <div className="shell">
    {mobile && <button className="scrim" aria-label="Close navigation" onClick={() => setMobile(false)} />}
    <aside className={'sidebar ' + (mobile ? 'open' : '')}>
      <a className="brand" href="#overview"><span><Layers3 size={22} strokeWidth={2.3} /></span><div>ContextPilot<small>{config?.public_mode ? 'HOSTED DEMO' : 'LOCAL WORKSPACE'}</small></div></a>
      <button className="mobile-close icon-button" aria-label="Close navigation" onClick={() => setMobile(false)}><X size={19} /></button>
      <nav aria-label="Workspace navigation">
        {navigation.map(({id, label, icon: Icon}, index) => <div key={id}>
          {index === 0 && <div className="nav-group">WORKSPACE</div>}
          {index === 5 && <div className="nav-group second">SYSTEM</div>}
          <a href={'#' + id} className={page === id ? 'active' : ''} aria-current={page === id ? 'page' : undefined}>
            <Icon size={18} strokeWidth={1.8} /><span>{label}</span>
          </a>
        </div>)}
      </nav>
      <div className="sidebar-status"><span className={'status-dot ' + (online ? 'on' : '')} />
        <div><b>{online ? 'API connected' : 'API starting or offline'}</b><small>{
          engine === 'loading' ? 'Loading optimization models' : engine === 'unavailable' ? 'Optimizer model unavailable' :
          available ? 'Model available' : engine === 'loaded' ? 'Optimizer loaded' : 'Optimizer loads on first run'
        }</small></div></div>
    </aside>
    <div className="workspace">
      <header className="topbar"><div className="breadcrumb">
        <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setMobile(true)}><Menu size={21} /></button>
        <span>Workspace</span><ChevronRight size={14} /><b>{active.label}</b>
      </div><div className="header-status"><span className={'status-dot ' + (available ? 'on' : '')} />{available ? 'LLM online' : 'LLM offline'}</div></header>
      <main className="page-content">
        {page === 'overview' && <Overview report={report} models={models} online={online} />}
        {page === 'playground' && <Playground
          files={files} query={query} context={context}
          setQuery={value => {setConsent(false); setQuery(value);}}
          setContext={value => {setConsent(false); setContext(value);}}
          options={options} setOptions={setOptions} models={models} model={model} setModel={setModel} config={config}
          uploading={uploading} busy={busy} upload={addFiles} remove={removeFile} uploadProgress={uploadProgress}
          consent={consent} setConsent={setConsent} demoCode={demoCode} setDemoCode={setDemoCode}
          loadDemo={config?.public_mode ? loadDemo : undefined}
          edit={(id, update) => {
            setConsent(false);
            setFiles(current => current.map(file => file.id === id ? {...file, ...update} : file));
          }}
          run={run} error={error} result={result} job={job} cancel={() => {
            if (job) api<Job>('/api/v1/jobs/' + job.id, {method:'DELETE'}).then(setJob).catch(failure => setError(message(failure)));
          }} />}
        <Suspense fallback={<div className="loading" role="status">Loading workspace view…</div>}>
          {page === 'explorer' && <Explorer run={result} />}
          {page === 'analytics' && <Analytics run={result} compare={comparison} />}
          {page === 'benchmarks' && <Benchmarks entries={catalog} />}
        </Suspense>
        {page === 'settings' && <SettingsPage options={options} setOptions={setOptions} model={model} setModel={setModel} models={models} config={config} />}
        {page === 'developer' && <Developer config={config} />}
      </main>
    </div>
  </div>;
}
