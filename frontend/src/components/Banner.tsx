import { useEffect, useState, type ReactNode } from 'react';

interface BannerProps {
  tone: 'bad' | 'loading';
  children: ReactNode;
  action?: { label: string; onClick: () => void };
}

export function Banner({ tone, children, action }: BannerProps) {
  return (
    <div className={`banner banner-${tone}`} role={tone === 'loading' ? 'status' : 'alert'}>
      <span>{children}</span>
      {action && (
        <button type="button" className="btn" onClick={action.onClick}>
          {action.label}
        </button>
      )}
    </div>
  );
}

// Mounted only while the model loads, so the count starts at 0 each time and re-renders nothing else.
export function LoadingBanner() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, []);
  return (
    <div className="banner banner-loading">
      <p role="status">Loading the model. The first start also downloads it, which takes a few minutes.</p>
      <span className="num" aria-hidden="true">
        {seconds} s
      </span>
    </div>
  );
}
