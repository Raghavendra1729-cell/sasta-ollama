import { useState, type FormEvent } from 'react';
import { forgetSecret, getSecret, saveSecret } from '../api/client';

export function SecretBanner({ rejections, onSaved }: { rejections: number; onSaved: () => void }) {
  const [value, setValue] = useState('');
  const [hadSecret, setHadSecret] = useState(() => getSecret() !== null);
  const [sentAt, setSentAt] = useState<number | null>(null);

  const rejected = sentAt === null ? hadSecret : rejections > sentAt;
  const checking = sentAt !== null && !rejected;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    saveSecret(value);
    setSentAt(rejections);
    setValue('');
    onSaved();
  };

  const forget = () => {
    forgetSecret();
    setHadSecret(false);
    setSentAt(null);
    onSaved();
  };

  return (
    <div className="banner banner-bad">
      <p role="status">
        {rejected ? 'That secret was rejected.' : checking ? 'Checking the secret.' : 'This server needs a shared secret.'}
      </p>
      <form className="secret-form" onSubmit={submit}>
        <label htmlFor="secret-input">Shared secret</label>
        <input
          id="secret-input"
          type="password"
          className="input"
          autoComplete="off"
          value={value}
          onChange={(e) => setValue(e.target.value)}
        />
        <button type="submit" className="btn" disabled={!value}>
          Save
        </button>
        {(rejected || checking) && (
          <button type="button" className="link-btn" onClick={forget}>
            Forget saved secret
          </button>
        )}
      </form>
    </div>
  );
}
