// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { Header } from './Header';

afterEach(cleanup);

const props = { view: 'load' as const, onSelect: () => {}, tokensPerSec: null, active: null, maxBatch: null };

describe('Header', () => {
  it('stays neutral until the server has answered', () => {
    render(<Header {...props} status="connecting" model={null} />);
    screen.getByText('Connecting');
    expect(screen.queryByText('no model')).toBeNull();
    expect(screen.queryByText('Loading model')).toBeNull();
  });

  it('shows the model once ready', () => {
    render(<Header {...props} status="ready" model="org/Qwen-3B" />);
    screen.getByText('Ready');
  });
});
