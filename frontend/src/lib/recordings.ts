import { parseAnswer, type RecordedAnswer } from './answer';
import { parseRecording, type Recording } from './recording';

export interface RunPair {
  on: Recording;
  off: Recording;
}

export interface Recordings {
  runs: RunPair | null;
  answer: RecordedAnswer | null;
}

// make record-demo writes these three files.
export function loadRecordings(files: Record<string, unknown>): Recordings {
  const file = (name: string) => files[`../data/recordings/${name}.json`];
  const on = parseRecording(file('batching-on'));
  const off = parseRecording(file('batching-off'));
  return { runs: on && off && { on, off }, answer: parseAnswer(file('answer')) };
}

export const RECORDED = loadRecordings(
  import.meta.glob('../data/recordings/*.json', { eager: true, import: 'default' })
);
