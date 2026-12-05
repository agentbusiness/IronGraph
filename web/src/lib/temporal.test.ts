import { describe, expect, it } from 'vitest';
import { formatValue } from './format';
import { formatDate, formatDateTime, formatDuration, formatTemporalPayload, formatTime } from './temporal';

const JAN_1_2024 = 1_704_067_200;

describe('temporal values', () => {
  it('writes dates as Cypher does, including years outside four digits', () => {
    expect(formatDate(0)).toBe('1970-01-01');
    expect(formatDate(19_723)).toBe('2024-01-01');
    expect(formatDate(-1)).toBe('1969-12-31');
    expect(formatDate(-719_528)).toBe('0000-01-01');
    expect(formatDate(2_932_897)).toBe('+10000-01-01');
  });

  it('writes local and offset times with Cypher fractional precision', () => {
    const oneTwoThree = (3_600 + 2 * 60 + 3) * 1_000_000_000;
    expect(formatTime(oneTwoThree)).toBe('01:02:03');
    expect(formatTime(oneTwoThree + 500_000_000)).toBe('01:02:03.500');
    expect(formatTime(oneTwoThree + 1_500)).toBe('01:02:03.000001500');
    expect(formatTime(oneTwoThree, 3_600)).toBe('01:02:03+01:00');
    expect(formatTime(oneTwoThree, -(5 * 3_600 + 30 * 60))).toBe('01:02:03-05:30');
  });

  it('writes local, UTC, fixed-offset, and named-zone datetimes', () => {
    expect(formatDateTime(JAN_1_2024, 0, null)).toBe('2024-01-01T00:00:00');
    expect(formatDateTime(JAN_1_2024, 250_000_000, 'UTC')).toBe('2024-01-01T00:00:00.250+00:00');
    expect(formatDateTime(JAN_1_2024, 0, '+05:30')).toBe('2024-01-01T05:30:00+05:30');
    expect(formatDateTime(JAN_1_2024, 0, 'Europe/Berlin')).toBe('2024-01-01T01:00:00+01:00[Europe/Berlin]');
    // Daylight saving time applies at the instant, not a fixed offset for the zone.
    expect(formatDateTime(1_719_792_000, 0, 'Europe/Berlin')).toBe('2024-07-01T02:00:00+02:00[Europe/Berlin]');
  });

  it('writes durations component by component', () => {
    expect(formatDuration(14, 3, 3_723, 500_000_000)).toBe('P1Y2M3DT1H2M3.5S');
    expect(formatDuration(0, 0, 0, 0)).toBe('PT0S');
    expect(formatDuration(0, 1, 0, 0)).toBe('P1D');
    expect(formatDuration(0, 0, -1, -500_000_000)).toBe('PT-1.5S');
  });

  it('reads the wire payloads the query API sends', () => {
    expect(formatTemporalPayload('date', 19_723)).toBe('2024-01-01');
    expect(formatTemporalPayload('time', { nanos: 0, offset_seconds: null })).toBe('00:00:00');
    expect(formatTemporalPayload('datetime', { seconds: JAN_1_2024, nanos: 0, timezone: 'UTC' }))
      .toBe('2024-01-01T00:00:00+00:00');
    expect(formatTemporalPayload('duration', { months: 0, days: 2, seconds: 0, nanos: 0 })).toBe('P2D');
    expect(formatTemporalPayload('date', '2024-01-01')).toBeUndefined();
  });

  it('renders typed temporal and bytes cells instead of placeholders', () => {
    expect(formatValue({ __kind: 'date', value: 19_723 })).toBe('2024-01-01');
    expect(formatValue({ __kind: 'datetime', value: { seconds: JAN_1_2024, nanos: 0, timezone: null } }))
      .toBe('2024-01-01T00:00:00');
    expect(formatValue({ __kind: 'bytes', value: [0, 255, 7] })).toBe('[3 bytes]');
    expect(formatValue({ __kind: 'date', value: 'not a day count' })).toBe('[invalid temporal value]');
  });
});
