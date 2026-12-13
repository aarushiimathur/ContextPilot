import { describe, expect, it } from 'vitest';
import { apiUrl } from './api';

describe('Cloud API origin', () => {
  it('uses the configured API for requests and preview links', () => {
    expect(apiUrl('/api/v1/upload', 'https://api.example')).toBe('https://api.example/api/v1/upload');
    expect(apiUrl('/health', '')).toBe('/health');
  });

  it('rejects third-party paths, credentials and path-based configuration', () => {
    expect(() => apiUrl('//other.example', 'https://api.example')).toThrow();
    expect(() => apiUrl('/health', 'https://name:secret@api.example')).toThrow();
    expect(() => apiUrl('/health', 'https://api.example/nested')).toThrow();
  });
});
