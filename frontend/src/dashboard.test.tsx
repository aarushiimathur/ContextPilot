import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { defaultOptions } from './api';
import { Overview } from './overview';
import { Playground } from './playground';
import { Analytics, Explorer } from './results';

afterEach(cleanup);

describe('Dashboard components', () => {
  it('renders saved synthetic evidence metrics and distinguishes an offline model', () => {
    render(<Overview online models={[]} report={{
      rows: [{}, {}], summary: {evaluation: {adaptive: {mean_evidence_recall: .868, mean_budget_compliant: 1}}},
    }} />);
    expect(screen.getByRole('heading', {name:'ContextPilot'})).toBeVisible();
    expect(screen.getByText('86.8%')).toBeVisible();
    expect(screen.getByText('No configured model is reachable')).toBeVisible();
  });

  it('allows optimization without a language model and requires evidence', () => {
    const run = vi.fn();
    const props = {
      files: [], query: 'What was measured?', context: 'Evidence was recorded.', setQuery: vi.fn(), setContext: vi.fn(),
      options: defaultOptions, setOptions: vi.fn(), models: [], model: '', setModel: vi.fn(), uploading: false,
      busy: null, upload: vi.fn(), remove: vi.fn(), edit: vi.fn(), run, cancel: vi.fn(),
    };
    const { rerender } = render(<Playground {...props} context="" />);
    expect(screen.getByRole('button', {name:'Optimize context'})).toBeDisabled();
    rerender(<Playground {...props} />);
    fireEvent.click(screen.getByRole('button', {name:'Optimize context'}));
    expect(run).toHaveBeenCalledWith('optimize');
    expect(screen.getByText(/No online model detected/)).toBeVisible();
  });

  it('keeps analytics and explorer empty before the first run', () => {
    render(<><Analytics /><Explorer /></>);
    expect(screen.getByText('Run an optimization to populate this dashboard.')).toBeVisible();
    expect(screen.getByText('Run an optimization to inspect its evidence.')).toBeVisible();
  });

  it('shows extracted document counts and warnings before optimizing', () => {
    render(<Playground files={[{
      id: 'document-file', filename: 'report.pdf', kind: 'document', size: 1024,
      preview: {status: 'extracted', format: 'pdf', page_count: 2, text_count: 3, image_count: 1,
        table_count: 0, warnings: ['A scanned page had no readable text.']},
    }]} query="What does the report say?" setQuery={vi.fn()} context="" setContext={vi.fn()}
      options={defaultOptions} setOptions={vi.fn()} models={[]} model="" setModel={vi.fn()}
      uploading={false} busy={null} upload={vi.fn()} remove={vi.fn()} edit={vi.fn()}
      run={vi.fn()} cancel={vi.fn()} />);
    expect(screen.getByText('Extracted')).toBeVisible();
    expect(screen.getByText(/2 pages/)).toBeVisible();
    expect(screen.getByText('3 text blocks · 1 images · 0 tables')).toBeVisible();
    expect(screen.getByRole('alert')).toHaveTextContent('A scanned page had no readable text.');
  });
});
