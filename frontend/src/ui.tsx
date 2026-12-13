import { AlertCircle, BarChart3, CheckCircle2, FileText, Images, Inbox, Table2 } from 'lucide-react';
import type { ReactNode } from 'react';
import { useEffect, useState } from 'react';
import { api } from './api';
import type { DocumentLocation, DocumentSource, TablePreview } from './api';

export function EvidenceImage({path, alt}: {path?: string | null; alt: string}) {
  const [preview, setPreview] = useState<{path: string; url: string}>();
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    let url: string | undefined;
    api<Blob>(path, {signal: controller.signal}, true).then(blob => {
      if (controller.signal.aborted) return;
      url = URL.createObjectURL(blob);
      setPreview({path, url});
    }).catch(() => {});
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [path]);
  return preview && preview.path === path
    ? <img src={preview.url} alt={alt} />
    : <span className="subtle">{alt}</span>;
}

export function locationLabel(location: DocumentLocation) {
  return [location.page && 'Page ' + location.page, location.block && 'Block ' + location.block,
    location.table && 'Table ' + location.table, location.image && 'Image ' + location.image,
    location.method === 'ocr' && 'OCR'].filter(Boolean).join(' · ');
}

export function SourceReference({source}: {source: DocumentSource}) {
  return <small className="subtle document-reference">{[source.filename, locationLabel(source)].filter(Boolean).join(' · ')}</small>;
}

export const modalityIcons = { text: FileText, image: Images, table: Table2 };

export function formatNumber(value: number | null | undefined, decimals = 0) {
  return value == null ? '—' : new Intl.NumberFormat(undefined, { maximumFractionDigits: decimals }).format(value);
}

export function formatBytes(value: number) {
  if (value < 1024) return value + ' B';
  return value < 1024 ** 2 ? formatNumber(value / 1024, 1) + ' KB' : formatNumber(value / 1024 ** 2, 1) + ' MB';
}

export function formatTime(value?: number | null) {
  if (value == null) return '—';
  return value < 1000 ? formatNumber(value, 1) + ' ms' : formatNumber(value / 1000, 2) + ' s';
}

export function percent(value: number | null | undefined) {
  return value == null ? '—' : formatNumber(value, 1) + '%';
}

export function PageTitle({ title, description, action }: {title: string; description: string; action?: ReactNode}) {
  return <div className="page-title"><div><h1>{title}</h1><p>{description}</p></div>{action}</div>;
}

export function Card({ title, description, action, children, className = '' }: {
  title?: string; description?: string; action?: ReactNode; children: ReactNode; className?: string;
}) {
  return <section className={'card ' + className}>
    {title && <header className="card-header"><div><h2>{title}</h2>{description && <p>{description}</p>}</div>{action}</header>}
    {children}
  </section>;
}

export function Metric({label, value, detail, icon = <BarChart3 size={18} />} : {
  label: string; value: ReactNode; detail?: ReactNode; icon?: ReactNode;
}) {
  return <div className="metric"><div className="metric-top"><span>{label}</span><span className="metric-icon">{icon}</span></div>
    <strong>{value}</strong>{detail && <small>{detail}</small>}</div>;
}

export function Notice({ children, positive = false }: {children: ReactNode; positive?: boolean}) {
  const Icon = positive ? CheckCircle2 : AlertCircle;
  return <div className={'notice ' + (positive ? 'positive' : '')} role={positive ? 'status' : 'alert'}><Icon size={18} /><div>{children}</div></div>;
}

export function Empty({text, action}: {text: string; action?: ReactNode}) {
  return <div className="empty"><Inbox size={30} /><p>{text}</p>{action}</div>;
}

export function TablePreviewPanel({ table }: {table: Partial<TablePreview>}) {
  if (!table.columns) return null;
  return <div className="source-table"><div className="table-scroll"><table>
    <thead><tr>{table.columns.map(name => <th key={name}>{name}</th>)}</tr></thead>
    <tbody>{table.rows?.map((row, index) => <tr key={index}>{row.map((cell, cellIndex) =>
      <td key={cellIndex}>{cell == null ? <span className="subtle">∅</span> : String(cell)}</td>)}</tr>)}</tbody>
  </table></div>{table.row_count != null && <small>{table.rows?.length ?? 0} of {table.row_count} source rows</small>}</div>;
}
