export type Strategy = 'fixed' | 'automatic' | 'conservative' | 'balanced' | 'aggressive';

export interface Options {
  strategy: Strategy;
  token_budget: number;
  max_images: number;
  max_image_bytes: number;
  text_threshold: number;
  image_threshold: number;
  table_threshold: number;
  text_weight: number;
  image_weight: number;
  table_weight: number;
  dynamic_fusion: boolean;
  text_compression: 'auto' | 'rules' | 'extractive' | 'redundant' | 'local';
  photo_max_edge: number | null;
  photo_quality: number;
}

export const defaultOptions: Options = {
  strategy: 'automatic', token_budget: 512, max_images: 4, max_image_bytes: 10_485_760,
  text_threshold: .35, image_threshold: .35, table_threshold: .35, text_weight: .5,
  image_weight: .5, table_weight: .5, dynamic_fusion: true, text_compression: 'auto',
  photo_max_edge: null, photo_quality: 88,
};

export interface TablePreview {
  table_id: string;
  columns: string[];
  rows: unknown[][];
  row_count: number;
  source?: DocumentSource;
  location?: DocumentLocation;
}

export interface DocumentLocation {
  page?: number;
  block?: number;
  table?: number;
  image?: number;
  kind?: string;
  method?: string;
}

export interface DocumentSource extends DocumentLocation {
  filename: string;
  upload_id: string;
}

export interface Upload {
  id: string;
  filename: string;
  kind: 'text' | 'image' | 'table' | 'document';
  size: number;
  preview: Partial<TablePreview> & {
    text?: string; width?: number; height?: number; status?: string; format?: string; page_count?: number | null;
    text_count?: number; image_count?: number; table_count?: number; warnings?: string[]; tables?: TablePreview[];
  };
  source?: DocumentSource;
  content_url?: string | null;
}

export interface TablePlan {
  aggregate?: 'sum' | 'count' | 'mean' | 'min' | 'max' | '';
  column?: string;
  filterColumn?: string;
  filterOperator?: '=' | '>' | '>=' | '<' | '<=' | 'quarter';
  filterValue?: string;
}

export interface Attachment extends Upload, TablePlan {
  caption?: string;
  table_id?: string;
  text_free_photo?: boolean;
  documentPlans?: Record<string, TablePlan>;
}

export interface Model {
  id: string;
  available: boolean;
  vision: boolean;
  provider: string;
  context_window: number;
}

export interface Configuration {
  default_strategy: Strategy;
  default_token_budget: number;
  default_image_count: number;
  default_image_bytes: number;
  input_formats: string[];
  upload_limit: number;
  document_file_limit?: number;
  upload_ttl_seconds: number;
  estimated_visual_tokens: number;
  model_window: number;
  provider: string;
  public_mode?: boolean;
  external_consent_required?: boolean;
  generation_access_code?: boolean;
}

export interface Generation {
  answer?: string;
  model?: string;
  input_tokens?: number | null;
  output_tokens?: number | null;
  latency_ms?: number;
  image_transport_base64_bytes?: number;
  measured_model_budget_satisfied?: boolean | null;
  error?: { code: string; message: string };
}

export interface Trace {
  decision_reasons?: string[];
  query_analysis?: { intents: string[]; required: string[]; confidence?: Record<string, number>; ambiguous?: boolean };
  fallback_attempted?: boolean;
  fallback_used?: boolean;
  fallback_reasons?: string[];
  image_relevance_scores?: Array<{image_id: string; score: number | null}>;
  image_actions?: Record<string, {method?: string; fallback?: string}>;
  tables?: Record<string, {source_rows?: number; unique_rows?: number; applicable_rows?: number; aggregation?: string; column_threshold?: number; row_threshold?: number; filters?: unknown[]}>;
  fusion_ranking?: Array<{modality: string; id: string; score: number}>;
  text_budget_satisfied?: boolean;
  image_budget_satisfied?: boolean;
  byte_budget_satisfied?: boolean;
  model_budget_satisfied?: boolean;
}

export interface Optimization {
  strategy: Strategy;
  original_context: string;
  original_images: Attachment[];
  original_tables: TablePreview[];
  text_chunks: Array<{id: string; text: string; retained: boolean; action?: string; score?: number; sources?: DocumentSource[]}>;
  trace: Trace;
  warnings: string[];
  metrics: {
    original_context_tokens: number;
    optimized_context_tokens: number;
    context_reduction_percent: number | null;
    estimated_model_prompt_tokens: number | null;
    optimization_ms: number;
    end_to_end_ms: number;
    budget_compliant: boolean;
  };
  result: {
    optimized_context: string;
    selected_tables: Array<{table_id: string; source: string; row_ids: string[]; columns: Array<{name: string}>; format: string; content: string; token_count: number; aggregated: boolean}>;
    selected_images: Array<{image_id: string; caption: string; preview_url: string; relevance_score: number | null; original_size_bytes: number; optimized_size_bytes: number}>;
    original_text_tokens: number;
    optimized_text_tokens: number;
    original_table_tokens: number;
    optimized_table_tokens: number;
    original_image_count: number;
    optimized_image_count: number;
    original_image_bytes: number;
    optimized_image_bytes: number;
    text_reduction_percent: number;
    image_reduction_percent: number;
  };
  generation?: Generation | null;
}

export interface Comparison {
  baseline: {context_tokens: number; images: number; image_bytes: number; generation: Generation};
  optimized: Optimization;
}

export interface Job {
  id: string;
  state: 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';
  progress: string;
  result?: Comparison;
  error?: { code: string; message: string };
}

export interface BenchmarkEntry {
  id: string;
  label: string;
  mode: 'fast' | 'live';
  synthetic: boolean;
  formats: string[];
}

export type MetricSet = Record<string, number | null>;
export interface BenchmarkReport {
  config?: {case_ids: string[]; variants: string[]; mode: string};
  summary?: Record<string, Record<string, MetricSet>>;
  rows?: Array<Record<string, unknown>>;
  cases?: Array<{name: string; measurements: Array<Record<string, unknown>>}>;
}

export class ApiError extends Error {
  constructor(message: string, public requestId?: string) {
    super(message);
  }
}

export function apiUrl(path: string, base = import.meta.env.VITE_API_URL as string | undefined): string {
  if (!/^\/(?!\/)[^\\]*$/.test(path)) throw new ApiError('Invalid API path.');
  if (!base) return path;
  const origin = new URL(base);
  if ((!import.meta.env.DEV && origin.protocol !== 'https:') ||
      !['https:', 'http:'].includes(origin.protocol) || origin.username || origin.password ||
      origin.pathname !== '/' || origin.search || origin.hash) {
    throw new ApiError('The API origin must be a secure HTTPS origin.');
  }
  return origin.origin + path;
}

let workspace: string | undefined;

function requestHeaders(headers?: HeadersInit) {
  const result = new Headers(headers);
  workspace ??= globalThis.crypto?.randomUUID?.();
  if (workspace) result.set('X-ContextPilot-Session', workspace);
  return result;
}

export async function api<T>(path: string, options?: RequestInit, binary = false): Promise<T> {
  let response: Response;
  const endpoint = apiUrl(path);
  const timeout = AbortSignal.timeout(import.meta.env.VITE_API_URL ? 110_000 : 310_000);
  try {
    response = await fetch(endpoint, {
      ...options, headers: requestHeaders(options?.headers), credentials: 'omit',
      signal: options?.signal ? AbortSignal.any([options.signal, timeout]) : timeout,
    });
  } catch {
    throw new ApiError(timeout.aborted
      ? 'The API request timed out. Try again or use fewer files.'
      : 'Could not reach the ContextPilot API. It may be starting up.');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const details = body?.error?.fields?.map((field: {field: string; message: string}) => field.field + ' — ' + field.message);
    throw new ApiError(details?.join(' · ') || body?.error?.message || 'Request failed (' + response.status + ').',
      response.headers.get('x-request-id') ?? undefined);
  }
  if (binary) return response.blob() as Promise<T>;
  return response.status === 204 ? undefined as T : response.json();
}

export function post<T>(path: string, body: unknown, demoCode?: string) {
  const headers = new Headers({'Content-Type': 'application/json'});
  if (demoCode) headers.set('X-ContextPilot-Demo-Code', demoCode);
  return api<T>(path, { method: 'POST', headers, body: JSON.stringify(body) });
}

export function message(error: unknown) {
  return error instanceof ApiError && error.requestId
    ? error.message + ' (request ' + error.requestId + ')'
    : error instanceof Error ? error.message : 'The request failed.';
}

export function download(name: string, content: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(content, null, 2)], { type: 'application/json' }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
