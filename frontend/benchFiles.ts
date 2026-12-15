import fs from 'node:fs';
import path from 'node:path';

export interface BenchFile {
  name: string;
  data: unknown;
}

export function readBenchFiles(dir: string): BenchFile[] {
  let names: string[];
  try {
    names = fs.readdirSync(dir).sort();
  } catch {
    return [];
  }
  const files: BenchFile[] = [];
  for (const name of names) {
    if (!name.endsWith('.json')) continue;
    try {
      files.push({ name, data: JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8')) });
    } catch {
      continue;
    }
  }
  return files;
}
