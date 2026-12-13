import { ArrowRight, AudioWaveform, Database, Layers3, Radio, ScanLine, ShieldCheck, Zap } from 'lucide-react';
import type { BenchmarkReport, Model } from './api';
import { Card, formatNumber, Metric, percent } from './ui';

export function Overview({ report, models, online }: {report?: BenchmarkReport; models: Model[]; online: boolean}) {
  const adaptive = report?.summary?.evaluation?.adaptive;
  const available = models.find(model => model.available);
  return <>
    <section className="welcome">
      <div className="welcome-content">
        <span className="hero-symbol"><Layers3 size={27} /></span>
        <h1>ContextPilot</h1>
        <p>Optimize the context sent to a language model. Keep the relevant text, images, and table evidence within a budget you control.</p>
        <div className="button-row"><a className="button primary" href="#playground">Open playground <ArrowRight size={17} /></a>
          <a className="button hero-secondary" href="#benchmarks">View benchmarks</a></div>
      </div>
      <div className="hero-decoration" aria-hidden="true"><div className="orbit outer" /><div className="orbit inner" /><div className="orbit-center"><Layers3 size={72} strokeWidth={1.25} /></div>
        <span className="orbit-satellite one"><Database size={21} /></span><span className="orbit-satellite two"><ScanLine size={21} /></span>
        <span className="orbit-satellite three"><AudioWaveform size={21} /></span></div>
    </section>
    <section className="overview-metrics" aria-label="Synthetic benchmark highlights">
      <div className="section-label"><h2>Synthetic benchmark highlights</h2><a href="#benchmarks">View results <ArrowRight size={14} /></a></div>
      <div className="metrics-grid three">
        <Metric label="Fast benchmark runs" value={formatNumber(report?.rows?.length)} detail="All cases, variants, and ablations" icon={<Zap size={17} />} />
        <Metric label="Adaptive evidence recall" value={adaptive?.mean_evidence_recall == null ? '—' : percent(adaptive.mean_evidence_recall * 100)}
          detail="Held-out synthetic cases" icon={<ScanLine size={17} />} />
        <Metric label="Adaptive budget compliance" value={adaptive?.mean_budget_compliant == null ? '—' : percent(adaptive.mean_budget_compliant * 100)}
          detail="Held-out synthetic cases" icon={<ShieldCheck size={17} />} />
      </div>
    </section>
    <div className="overview-bottom">
      <Card title="How context moves through the engine">
        <div className="flow">
          {[['Ingest', 'Text, images & tables'], ['Optimize', 'Relevance, deduplication & aggregates'], ['Pack', 'Evidence & model budgets'], ['Generate', 'Optional local model']].map(([title, desc], index) =>
            <div className="flow-row" key={title}><span>{index + 1}</span><div><b>{title}</b><small>{desc}</small></div></div>)}
        </div>
      </Card>
      <Card title="Local runtime" description="Optimization is available independently of model generation.">
        <div className="runtime"><div><div className="runtime-icon"><Radio size={18} /></div><div><b>Optimization engine</b><small>{online ? 'API is reachable' : 'API is offline'}</small></div></div>
          <div><div className="runtime-icon"><Layers3 size={18} /></div><div><b>Language model</b><small>{available?.id || 'No configured model is reachable'}</small></div></div></div>
        <a className="text-link" href="#settings">Runtime settings <ArrowRight size={15} /></a>
      </Card>
    </div>
  </>;
}
