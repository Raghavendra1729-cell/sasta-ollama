// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { promptPlaceholder } from './keyboard';

afterEach(() => vi.unstubAllGlobals());

const device = (fine: boolean, platform: string) => {
  vi.stubGlobal('matchMedia', () => ({ matches: fine }));
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue(platform);
};

describe('promptPlaceholder', () => {
  it('has no key hint on a touch screen', () => {
    device(false, 'iPhone');
    expect(promptPlaceholder()).toBe('Ask something.');
  });
  it('says Command on a Mac with a mouse', () => {
    device(true, 'MacIntel');
    expect(promptPlaceholder()).toBe('Ask something. Command-Enter sends.');
  });
  it('says Ctrl elsewhere', () => {
    device(true, 'Win32');
    expect(promptPlaceholder()).toBe('Ask something. Ctrl-Enter sends.');
  });
});
