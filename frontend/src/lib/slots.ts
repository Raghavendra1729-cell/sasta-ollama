import type { TimelineState } from './timeline';

// Batching off draws one slot, so every count on the page uses the same cap.
export const visibleSlots = (timeline: TimelineState): number => (timeline.batching === 'off' ? 1 : timeline.lanes);

export const busySlots = (timeline: TimelineState): number =>
  timeline.tracks.filter((t) => t.live && t.lane < visibleSlots(timeline)).length;
