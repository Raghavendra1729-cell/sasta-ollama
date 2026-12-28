import type { ReactNode } from 'react';
import type { ServerStatus } from '../hooks/useServerStats';

/** Says why the buttons on a page are off. Silent before the first answer from the server. */
export function NotReady({ status, children }: { status: ServerStatus; children: ReactNode }) {
  return status === 'ready' || status === 'connecting' ? null : <p className="note-warn">{children}</p>;
}
