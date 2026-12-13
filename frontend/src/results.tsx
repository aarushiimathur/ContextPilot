import { ArrowDownToLine, CheckCircle2, CircleDashed, Gauge, Images, Timer, Workflow } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { download } from './api';
import type { Comparison, Optimization } from './api';
import { Card, Empty, EvidenceImage, formatBytes, formatNumber, formatTime, Metric, Notice, PageTitle, percent, SourceReference, TablePreviewPanel } from './ui';
import { strategies } from './playground';

const bounds = [
  ['Context tokens', 'text_budget_satisfied'], ['Image count', 'image_budget_satisfied'],
  ['Image bytes', 'byte_budget_satisfied'], ['Estimated model window', 'model_budget_satisfied'],
] as const;

export function BudgetChecks({result}: {result: Optimization}) {
  return <div className="budget-grid">{bounds.filter(([, key]) => typeof result.trace[key] === 'boolean')
    .map(([label, key]) => <div key={key}><span>{label}</span><b className={result.trace[key] ? 'good-text' : 'bad-text'}>
      {result.trace[key] ? 'Within limit' : 'Exceeded'}</b></div>)}</div>;
}

export function Explorer({ run }: {run?: Optimization}) {
  if (!run) return <><PageTitle title="Optimization Explorer" description="Inspect retained evidence and the decisions behind it." />
    <Card><Empty text="Run an optimization to inspect its evidence." action={<a className="button primary" href="#playground">Open playground</a>} /></Card></>;
  const {result, trace} = run;
  return <>
    <PageTitle title="Optimization Explorer" description="Review what the engine retained, removed, and measured."
      action={<button className="button secondary" onClick={() => download('contextpilot-result.json', run)}><ArrowDownToLine size={17} /> Export result</button>} />
    {run.warnings.map((warning, index) => <Notice key={index}>{warning}</Notice>)}
    <div className="row-pair">
      <Card title="Original context" description="Submitted text and raw table evidence."><pre className="context-code">{run.original_context || 'No text or table context.'}</pre></Card>
      <Card title="Optimized context" description="Packed text and serialized tables.">
        <pre className="context-code">{[result.optimized_context, ...result.selected_tables.map(table => table.content)].filter(Boolean).join('\n\n') || 'No text or table context fits this run.'}</pre>
      </Card>
    </div>
    <Card title="Strategy and evidence limits">
      <div className="strategy-line"><span className="tag">{strategies[run.strategy]}</span>
        {trace.query_analysis?.intents.map(intent => <span className="tag quiet" key={intent}>{intent.replaceAll('_', ' ')}</span>)}</div>
      {trace.decision_reasons?.length ? <ul className="plain-list">{trace.decision_reasons.map(reason => <li key={reason}>{reason}</li>)}</ul> : null}
      {trace.fallback_attempted && <p className="subtle">{trace.fallback_used ? 'Conservative retry selected.' : 'Conservative retry attempted.'}</p>}
      <BudgetChecks result={run} />
    </Card>
    <Card title="Text evidence">
      {run.text_chunks.length ? <div className="trace-list">{run.text_chunks.map(chunk => <div className="trace-row" key={chunk.id}>
        <span className={'tag ' + (chunk.retained ? 'success' : 'quiet')}>{chunk.retained ? 'Retained' : 'Removed'}</span>
        <div><span className="subtle">Chunk {chunk.id}{chunk.action ? ' · ' + chunk.action : ''}</span><p>{chunk.text}</p>
          {chunk.sources?.map((source, index) => <SourceReference key={index} source={source} />)}</div>
        <b>{formatNumber(chunk.score, 3)}</b>
      </div>)}</div> : <p className="subtle">No text chunks were produced.</p>}
    </Card>
    <Card title="Image evidence" description="Previews show the submitted images. Byte counts reflect files selected for the model.">
      {run.original_images.length ? <div className="evidence-images">{run.original_images.map(image => {
        const selected = result.selected_images.find(item => item.image_id === image.id);
        const score = trace.image_relevance_scores?.find(item => item.image_id === image.id);
        const action = trace.image_actions?.[image.id];
        return <article key={image.id}><EvidenceImage path={image.content_url} alt={image.caption || image.filename} />
          <div><b>{image.filename}</b><span className={'tag ' + (selected ? 'success' : 'quiet')}>{selected ? 'Selected' : 'Removed'}</span></div>
          <small>Relevance {formatNumber(score?.score ?? selected?.relevance_score, 3)}</small>
          <small>{selected ? formatBytes(selected.original_size_bytes) + ' → ' + formatBytes(selected.optimized_size_bytes) : formatBytes(image.size)}</small>
          {image.source && <SourceReference source={image.source} />}
          {action?.method && <small>{action.method}{action.fallback ? ' · ' + action.fallback : ''}</small>}</article>;
      })}</div> : <p className="subtle">No images were submitted.</p>}
    </Card>
    <Card title="Table evidence">
      {run.original_tables.length ? run.original_tables.map(table => {
        const selected = result.selected_tables.find(item => item.table_id === table.table_id);
        const details = trace.tables?.[table.table_id];
        return <div className="trace-table" key={table.table_id}><div className="section-label"><h3>{table.table_id}</h3>
          <span className={'tag ' + (selected ? 'success' : 'quiet')}>{selected?.aggregated ? 'Aggregate' : selected ? 'Selected' : 'Removed'}</span></div>
          {details?.applicable_rows != null && <small>{details.applicable_rows} applicable source rows</small>}
          {table.source && <SourceReference source={table.source} />}
          {details?.filters?.length ? <pre>{JSON.stringify(details.filters, null, 2)}</pre> : null}
          {selected && <><p className="subtle">Columns {selected.columns.map(column => column.name).join(', ')}</p>
            <p className="subtle">Source rows {selected.row_ids.slice(0, 100).join(', ')}{selected.row_ids.length > 100 ? ' …' : ''}</p>
            <pre className="context-code small">{selected.content}</pre></>}
          <details><summary>Original table preview</summary><TablePreviewPanel table={table} /></details></div>;
      }) : <p className="subtle">No tables were submitted.</p>}
    </Card>
    <Card title="Fusion ranking">
      {trace.fusion_ranking?.length ? <div className="table-scroll"><table><thead><tr><th>Modality</th><th>Source ID</th><th>Fusion score</th></tr></thead>
        <tbody>{trace.fusion_ranking.map(row => <tr key={row.modality + row.id}><td>{row.modality}</td><td className="mono">{row.id}</td><td>{formatNumber(row.score, 4)}</td></tr>)}</tbody>
      </table></div> : <p className="subtle">No fusion scores were produced.</p>}
    </Card>
  </>;
}

export function Analytics({run, compare}: {run?: Optimization; compare?: Comparison}) {
  if (!run) return <><PageTitle title="Analytics" description="Review context savings and model performance for the latest run." />
    <Card><Empty text="Run an optimization to populate this dashboard." action={<a className="button primary" href="#playground">Open playground</a>} /></Card></>;
  const {result, metrics, generation} = run;
  const chart = [{ label: 'Original', tokens: metrics.original_context_tokens }, { label: 'Optimized', tokens: metrics.optimized_context_tokens }];
  const tableReduction = result.original_table_tokens > 0
    ? 100 * (1 - result.optimized_table_tokens / result.original_table_tokens) : null;
  const bytesReduction = result.original_image_bytes > 0
    ? 100 * (1 - result.optimized_image_bytes / result.original_image_bytes) : null;
  return <>
    <PageTitle title="Analytics" description="Evaluate context size, measured model usage, and run latency."
      action={<button className="button secondary" onClick={() => download('contextpilot-analytics.json', compare ?? run)}><ArrowDownToLine size={17} /> Export analytics</button>} />
    <div className="metrics-grid four">
      <Metric label="Context reduction" value={percent(metrics.context_reduction_percent)} detail="Reference tokenizer estimate" icon={<Gauge size={17} />} />
      <Metric label="Estimated model prompt" value={formatNumber(metrics.estimated_model_prompt_tokens)} detail="Adaptive model profile" />
      <Metric label="Measured prompt tokens" value={formatNumber(generation?.input_tokens)} detail="Provider-reported usage" icon={<Workflow size={17} />} />
      <Metric label="Measured output tokens" value={formatNumber(generation?.output_tokens)} detail="Provider-reported usage" />
    </div>
    <div className="row-pair">
      <Card title="Estimated context tokens" description="Original and optimized text and table context.">
        <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={chart} margin={{left: 4, right: 12, top: 10}}>
          <CartesianGrid vertical={false} stroke="#e1e8ef" /><XAxis dataKey="label" axisLine={false} tickLine={false} />
          <YAxis axisLine={false} tickLine={false} allowDecimals={false} /><Tooltip /><Bar dataKey="tokens" name="Context tokens" fill="#278788" radius={[6, 6, 0, 0]} maxBarSize={95} />
        </BarChart></ResponsiveContainer></div>
      </Card>
      <Card title="Evidence reduction">
        <div className="key-values">
          <div><span>Text tokens</span><b>{result.original_text_tokens} → {result.optimized_text_tokens} · {percent(result.text_reduction_percent)}</b></div>
          <div><span>Images</span><b>{result.original_image_count} → {result.optimized_image_count} · {percent(result.image_reduction_percent)}</b></div>
          <div><span>Image disk bytes</span><b>{formatBytes(result.original_image_bytes)} → {formatBytes(result.optimized_image_bytes)} · {percent(bytesReduction)}</b></div>
          <div><span>Image transport bytes</span><b>{generation?.image_transport_base64_bytes == null ? '—' : formatBytes(generation.image_transport_base64_bytes)}</b></div>
          <div><span>Table tokens</span><b>{result.original_table_tokens} → {result.optimized_table_tokens} · {percent(tableReduction)}</b></div>
        </div>
      </Card>
    </div>
    <div className="metrics-grid three">
      <Metric label="Optimization latency" value={formatTime(metrics.optimization_ms)} icon={<Timer size={17} />} />
      <Metric label="Model latency" value={formatTime(generation?.latency_ms)} icon={<Timer size={17} />} />
      <Metric label="End-to-end latency" value={formatTime(metrics.end_to_end_ms)} icon={<Timer size={17} />} />
    </div>
    <Card title="Budget compliance" action={<span className={'tag ' + (metrics.budget_compliant ? 'success' : 'quiet')}>
      {metrics.budget_compliant ? <CheckCircle2 size={14} /> : <CircleDashed size={14} />}{metrics.budget_compliant ? 'Within budget' : 'Exceeded limit'}</span>}>
      <BudgetChecks result={run} />
      {generation?.measured_model_budget_satisfied != null && <p className="subtle">Measured provider window {generation.measured_model_budget_satisfied ? 'within limit' : 'exceeded'}.</p>}
    </Card>
    {compare && <Card title="Baseline comparison" description="Raw and optimized answers use the same configured provider.">
      <div className="table-scroll"><table><thead><tr><th>Run</th><th>Context tokens</th><th>Measured prompt</th><th>Output</th><th>Model latency</th></tr></thead>
        <tbody><tr><td>Raw baseline</td><td>{compare.baseline.context_tokens}</td><td>{formatNumber(compare.baseline.generation.input_tokens)}</td>
          <td>{formatNumber(compare.baseline.generation.output_tokens)}</td><td>{formatTime(compare.baseline.generation.latency_ms)}</td></tr>
          <tr><td>Optimized</td><td>{metrics.optimized_context_tokens}</td><td>{formatNumber(generation?.input_tokens)}</td>
            <td>{formatNumber(generation?.output_tokens)}</td><td>{formatTime(generation?.latency_ms)}</td></tr></tbody></table></div>
      <div className="row-pair answer-pair"><div><h3>Raw answer</h3><pre>{compare.baseline.generation.answer || compare.baseline.generation.error?.message || 'No answer returned.'}</pre></div>
        <div><h3>Optimized answer</h3><pre>{generation?.answer || generation?.error?.message || 'No answer returned.'}</pre></div></div>
    </Card>}
    <p className="notice-inline"><Images size={15} /> Evidence accuracy is reported in benchmarks with validated ground truth.</p>
  </>;
}
