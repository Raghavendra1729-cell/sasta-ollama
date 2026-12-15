const isMac = () => /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent);

export function sendHint(): string | null {
  if (typeof matchMedia !== 'function' || !matchMedia('(hover: hover) and (pointer: fine)').matches) return null;
  return `${isMac() ? 'Command' : 'Ctrl'}-Enter sends.`;
}

export const promptPlaceholder = () => ['Ask something.', sendHint()].filter(Boolean).join(' ');
