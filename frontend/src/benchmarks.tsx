import { ArrowDownToLine, BarChart3, FlaskConical, Timer } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, apiUrl, message } from './api';
import type { BenchmarkEntry, BenchmarkReport, MetricSet } from './api';
import { Card, Empty, formatNumber, formatTime, Metric, Notice, PageTitle, percent } from './ui';

const names: Record<string, string> = {
  raw: 'Raw context', text_only: 'Text optimization', text_image: 'Text-image optimization',
  fixed: 'Fixed three-modality', adaptive: 'Adaptive three-modality', full: 'Full structured optimization',
};
const base = ['raw', 'text_only', 'text_image', 'fixed', 'adaptive', 'full'];
const nameOf = (key: string) => names[key] || key.replace(/^without_/, 'Without ').replaceAll('_', ' ');
const ratio = (value: number | null | undefined) => value == null ? '—' : percent(value * 100);

function ResultsTable({entries, live}: {entries: Array<[string, MetricSet]>; live: boolean}) {
  return <div className="table-scroll"><table><thead><tr>
    <th>Variant</th><th>Runs</th><th>Context tokens</th>{live && <th>Prompt tokens</th>}
    <th>Evidence precision</th><th>Evidence recall</th><th>Numeric correct</th><th>Budget compliant</th>
    <th>Median prep</th><th>p95 prep</th>{live && <th>Median LLM</th>}
  </tr></thead><tbody>{entries.map(([variant, row]) => <tr key={variant}>
    <td><b>{nameOf(variant)}</b></td><td>{formatNumber(row.runs)}</td><td>{formatNumber(row.mean_estimated_context_tokens, 1)}</td>
    {live && <td>{formatNumber(row.mean_actual_prompt_tokens, 1)}</td>}
    <td>{ratio(row.mean_evidence_precision)}</td><td>{ratio(row.mean_evidence_recall)}</td>
    <td>{ratio(live ? row.mean_numerical_answer_correct : row.mean_deterministic_aggregate_correct)}</td>
    <td>{ratio(row.mean_budget_compliant)}</td><td>{formatTime(row.median_optimization_ms)}</td>
    <td>{formatTime(row.p95_optimization_ms)}</td>{live && <td>{formatTime(row.median_llm_ms)}</td>}
  </tr>)}</tbody></table></div>;
}

export function Benchmarks({entries}: {entries: BenchmarkEntry[]}) {
  const [selected, setSelected] = useState('adaptive_fast');
  const [split, setSplit] = useState('evaluation');
  const [report, setReport] = useState<BenchmarkReport>();
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const effective = entries.some(entry => entry.id === selected) ? selected : (entries[0]?.id || '');
  const descriptor = entries.find(entry => entry.id === effective);
  useEffect(() => {
    if (!effective) return;
    let active = true;
    setLoading(true);
    setError('');
    setReport(undefined);
    api<BenchmarkReport>('/api/v1/benchmarks/' + effective)
      .then(data => {if (active) setReport(data);})
      .catch(error => {if (active) setError(message(error));})
      .finally(() => {if (active) setLoading(false);});
    return () => {active = false;};
  }, [effective]);
  const available = Object.keys(report?.summary ?? {});
  const effectiveSplit = available.includes(split) ? split : (available.includes('all') ? 'all' : available[0]);
  const source = report?.summary?.[effectiveSplit] ?? {};
  const primary = base.filter(key => key in source).map(key => [key, source[key]] as [string, MetricSet]);
  const ablations = Object.entries(source).filter(([key]) => key.startsWith('without_'));
  const chart = primary.map(([key, value]) => ({
    label: nameOf(key), context: value.mean_estimated_context_tokens,
    prompt: value.mean_actual_prompt_tokens,
  }));
  const live = descriptor?.mode === 'live';
  const reportUrl = apiUrl('/api/v1/benchmarks/' + effective);
  return <>
    <PageTitle title="Benchmarks" description="Compare measured optimization strategies on the synthetic evaluation corpus."
      action={descriptor && <div className="button-row">
        <a className="button secondary compact" href={reportUrl} download={effective + '.json'}><ArrowDownToLine size={16} /> JSON</a>
        {descriptor.formats.includes('csv') && <a className="button secondary compact" href={reportUrl + '?format=csv'} download>
          <ArrowDownToLine size={16} /> CSV</a>}</div>} />
    <Card className="benchmark-filters">
      <label className="field"><span>Report</span><select value={effective} onChange={event => setSelected(event.target.value)}>
        {entries.map(entry => <option value={entry.id} key={entry.id}>{entry.label} · {entry.mode === 'fast' ? 'Fast' : 'Live LLM'}</option>)}
      </select></label>
      {available.length > 0 && <label className="field"><span>Case split</span><select value={effectiveSplit} onChange={event => setSplit(event.target.value)}>
        {available.map(value => <option value={value} key={value}>{value === 'evaluation' ? 'Held-out evaluation' : value === 'all' ? 'All cases' : 'Development'}</option>)}</select></label>}
      <span className="tag"><FlaskConical size={15} /> Synthetic data</span>
    </Card>
    {error && <Notice>{error}</Notice>}
    {loading && <div className="loading" role="status">Loading benchmark report…</div>}
    {!descriptor && <Card><Empty text="No saved reports are currently available from the backend." /></Card>}
    {primary.length > 0 && <>
      <div className="metrics-grid three">
        <Metric label="Adaptive evidence recall" value={ratio(source.adaptive?.mean_evidence_recall)} icon={<BarChart3 size={17} />} />
        <Metric label="Adaptive budget compliance" value={ratio(source.adaptive?.mean_budget_compliant)} />
        <Metric label="Adaptive p95 preparation" value={formatTime(source.adaptive?.p95_optimization_ms)} icon={<Timer size={17} />} />
      </div>
      <Card title="Token comparison" description={live ? 'Reference context estimates and provider-measured prompt usage.' : 'Mean estimated text and table context tokens per run.'}>
        <div className="chart wide"><ResponsiveContainer width="100%" height="100%"><BarChart data={chart} margin={{top: 10, left: 10, right: 20, bottom: 5}}>
          <CartesianGrid vertical={false} stroke="#e1e8ef" /><XAxis dataKey="label" axisLine={false} tickLine={false} />
          <YAxis axisLine={false} tickLine={false} /><Tooltip /><Bar dataKey="context" name="Estimated context" fill="#278788" radius={[6, 6, 0, 0]} maxBarSize={76} />
          {live && <Bar dataKey="prompt" name="Measured prompt" fill="#5274b0" radius={[6, 6, 0, 0]} maxBarSize={76} />}
        </BarChart></ResponsiveContainer></div>
      </Card>
      <Card title="Strategy comparison"><ResultsTable entries={primary} live={live} /></Card>
      {ablations.length > 0 && <Card title="Adaptive ablations" description="Each variant disables one adaptive component."><ResultsTable entries={ablations} live={live} /></Card>}
    </>}
    {report?.cases?.map(item => <Card key={item.name} title={item.name.replaceAll('_', ' ')} description="Saved structured-data benchmark measurements.">
      <div className="table-scroll"><table><thead><tr><th>Variant</th><th>Context tokens</th><th>Measured prompt</th><th>Evidence recall</th><th>Numeric correct</th><th>Median prep</th><th>LLM latency</th></tr></thead>
        <tbody>{item.measurements.map(row => {
          const usage = row.llm as {input_tokens?: number; latency_ms?: number} | undefined;
          return <tr key={String(row.mode)}><td>{nameOf(String(row.mode))}</td><td>{formatNumber(row.estimated_context_tokens as number)}</td>
            <td>{formatNumber(usage?.input_tokens)}</td><td>{ratio(row.mean_evidence_retention as number)}</td>
            <td>{typeof row.llm_total_correct === 'boolean' ? row.llm_total_correct ? 'Yes' : 'No' : '—'}</td>
            <td>{formatTime(row.median_preparation_ms as number)}</td><td>{formatTime(usage?.latency_ms)}</td></tr>;
        })}</tbody></table></div></Card>)}
  </>;
}
