import { describe, expect, it } from 'vitest';
import { chosenOf, leastCertain, parseAnswer, toSteps } from './answer';
import { fakeAnswer } from './recording.fixture';

describe('parseAnswer', () => {
  it('accepts a recorded answer', () => {
    const answer = fakeAnswer();
    expect(parseAnswer(answer)).toBe(answer);
  });

  it.each([
    ['nothing', undefined],
    ['another format', { ...fakeAnswer(), format: 9 }],
    ['no steps', { ...fakeAnswer(), steps: [] }],
    ['a step without probabilities', { ...fakeAnswer(), steps: [{ text: 'a', itl_ms: 1, batch_size: 1, top5: [] }] }],
    ['a probability that is no number', { ...fakeAnswer(), steps: [{ text: 'a', itl_ms: 1, batch_size: 1, top5: [{ token: 'a', p: '1' }] }] }],
    ['no request numbers', { ...fakeAnswer(), stats: {} }],
  ])('refuses %s', (_name, raw) => {
    expect(parseAnswer(raw)).toBeNull();
  });
});

describe('toSteps', () => {
  it('gives the steps the Playground draws', () => {
    expect(toSteps(fakeAnswer())[1]).toEqual({
      index: 1,
      text: ' rain',
      itlMs: 20,
      batchSize: 1,
      top5: [{ token: ' wind', p: 0.6 }, { token: ' rain', p: 0.3 }],
    });
  });
});

describe('chosenOf', () => {
  const step = (text: string) => ({ index: 0, text, itlMs: 1, batchSize: 1, top5: [{ token: '7', p: 0.8 }, { token: ' x', p: 0.1 }] });

  it('finds the candidate that became the text of the step', () => {
    expect(chosenOf(step(' x'))?.p).toBe(0.1);
  });
  it('finds a digit that came together with the space before it', () => {
    expect(chosenOf(step(' 7'))?.p).toBe(0.8);
  });
  it('gives nothing when the chosen token was not among the five', () => {
    expect(chosenOf(step(' y'))).toBeUndefined();
  });
});

describe('leastCertain', () => {
  const step = (index: number, text: string, p: number, token = text) => ({ index, text, itlMs: 1, batchSize: 1, top5: [{ token, p }] });

  it('finds the word whose own probability was lowest', () => {
    expect(leastCertain(toSteps(fakeAnswer()))).toBe(1);
  });
  it('skips spaces and tokens that were not among the five', () => {
    expect(leastCertain([step(0, 'a', 0.9), step(1, '\n', 0.1), step(2, ' b', 0.2, ' c'), step(3, ' d', 0.5)])).toBe(3);
  });
});
