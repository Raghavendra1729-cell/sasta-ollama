import { parseRecording, type Recording } from './recording';

export function loadRecordings(files: Record<string, unknown>): Recording[] {
  return Object.values(files)
    .map(parseRecording)
    .filter((r): r is Recording => r !== null)
    .sort((a, b) => Date.parse(b.recorded_at) - Date.parse(a.recorded_at));
}

export const RECORDINGS = loadRecordings(
  import.meta.glob('../data/recordings/*.json', { eager: true, import: 'default' })
);
