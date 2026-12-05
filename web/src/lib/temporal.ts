/**
 * Text for the temporal values the query API sends as typed numbers, written the way Cypher's own
 * `toString()` writes them, so a value reads the same in the console as in a query result string.
 *
 * Wire shapes: a date is days since 1970-01-01; a time is nanoseconds since midnight with an
 * optional UTC offset in seconds; a datetime is UTC epoch seconds and nanoseconds with an optional
 * zone (`UTC`, a fixed offset such as `+05:30`, or an IANA name); a duration is months, days,
 * seconds, and nanoseconds.
 */
import { isRecord } from './guards';

const NANOS_PER_SECOND = 1_000_000_000;
const SECONDS_PER_DAY = 86_400;

const pad = (value: number, width = 2) => String(Math.trunc(Math.abs(value))).padStart(width, '0');

/** Civil date for a day count since 1970-01-01 (proleptic Gregorian, any sign). */
function civilFromDays(days: number): { year: number; month: number; day: number } {
  const z = days + 719_468;
  const era = Math.floor(z / 146_097);
  const dayOfEra = z - era * 146_097;
  const yearOfEra = Math.floor((dayOfEra - Math.floor(dayOfEra / 1_460) + Math.floor(dayOfEra / 36_524)
    - Math.floor(dayOfEra / 146_096)) / 365);
  const dayOfYear = dayOfEra - (365 * yearOfEra + Math.floor(yearOfEra / 4) - Math.floor(yearOfEra / 100));
  const monthIndex = Math.floor((5 * dayOfYear + 2) / 153);
  const day = dayOfYear - Math.floor((153 * monthIndex + 2) / 5) + 1;
  const month = monthIndex < 10 ? monthIndex + 3 : monthIndex - 9;
  const year = yearOfEra + era * 400 + (month <= 2 ? 1 : 0);
  return { year, month, day };
}

function formatYear(year: number): string {
  if (year >= 0 && year <= 9_999) return pad(year, 4);
  return year < 0 ? `-${pad(-year, 4)}` : `+${year}`;
}

/** Fractional seconds with 0, 3, 6, or 9 digits, as Cypher prints them. */
function fraction(nanos: number): string {
  if (nanos === 0) return '';
  const digits = String(nanos).padStart(9, '0');
  if (nanos % 1_000_000 === 0) return `.${digits.slice(0, 3)}`;
  if (nanos % 1_000 === 0) return `.${digits.slice(0, 6)}`;
  return `.${digits}`;
}

function formatOffset(offsetSeconds: number): string {
  const sign = offsetSeconds < 0 ? '-' : '+';
  const absolute = Math.abs(offsetSeconds);
  const hours = Math.floor(absolute / 3_600);
  const minutes = Math.floor((absolute % 3_600) / 60);
  const seconds = absolute % 60;
  return `${sign}${pad(hours)}:${pad(minutes)}${seconds ? `:${pad(seconds)}` : ''}`;
}

function wallClock(epochSeconds: number, nanos: number): string {
  const days = Math.floor(epochSeconds / SECONDS_PER_DAY);
  const secondOfDay = epochSeconds - days * SECONDS_PER_DAY;
  const { year, month, day } = civilFromDays(days);
  const hours = Math.floor(secondOfDay / 3_600);
  const minutes = Math.floor((secondOfDay % 3_600) / 60);
  const seconds = secondOfDay % 60;
  return `${formatYear(year)}-${pad(month)}-${pad(day)}T${pad(hours)}:${pad(minutes)}:${pad(seconds)}${fraction(nanos)}`;
}

export function formatDate(days: number): string {
  const { year, month, day } = civilFromDays(days);
  return `${formatYear(year)}-${pad(month)}-${pad(day)}`;
}

export function formatTime(nanosOfDay: number, offsetSeconds?: number | null): string {
  const seconds = Math.floor(nanosOfDay / NANOS_PER_SECOND);
  const nanos = nanosOfDay - seconds * NANOS_PER_SECOND;
  const local = `${pad(Math.floor(seconds / 3_600))}:${pad(Math.floor((seconds % 3_600) / 60))}:${pad(seconds % 60)}${fraction(nanos)}`;
  return typeof offsetSeconds === 'number' ? `${local}${formatOffset(offsetSeconds)}` : local;
}

function fixedOffsetSeconds(zone: string): number | undefined {
  const match = /^([+-])(\d{2}):(\d{2})(?::(\d{2}))?$/.exec(zone);
  if (!match) return undefined;
  const total = Number(match[2]) * 3_600 + Number(match[3]) * 60 + Number(match[4] ?? 0);
  return match[1] === '-' ? -total : total;
}

/** Offset of an IANA zone at one instant, in seconds; undefined if the zone is unknown here. */
function zoneOffsetSeconds(zone: string, epochSeconds: number): number | undefined {
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: zone,
      hourCycle: 'h23',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      era: 'short',
    }).formatToParts(new Date(epochSeconds * 1_000));
    const part = (type: string) => Number(parts.find((entry) => entry.type === type)?.value ?? 0);
    const era = parts.find((entry) => entry.type === 'era')?.value;
    const year = era === 'BC' ? 1 - part('year') : part('year');
    const asUtc = Date.UTC(year, part('month') - 1, part('day'), part('hour'), part('minute'), part('second'));
    return Math.round(asUtc / 1_000 - epochSeconds);
  } catch {
    return undefined;
  }
}

export function formatDateTime(epochSeconds: number, nanos: number, zone?: string | null): string {
  if (zone === null || zone === undefined) return wallClock(epochSeconds, nanos);
  if (zone === 'UTC') return `${wallClock(epochSeconds, nanos)}+00:00`;
  const fixed = fixedOffsetSeconds(zone);
  if (fixed !== undefined) return `${wallClock(epochSeconds + fixed, nanos)}${formatOffset(fixed)}`;
  const offset = zoneOffsetSeconds(zone, epochSeconds);
  if (offset === undefined) return `${wallClock(epochSeconds, nanos)}Z[${zone}]`;
  return `${wallClock(epochSeconds + offset, nanos)}${formatOffset(offset)}[${zone}]`;
}

export function formatDuration(months: number, days: number, seconds: number, nanos: number): string {
  let rendered = 'P';
  const years = Math.trunc(months / 12);
  const remainingMonths = months % 12;
  if (years !== 0) rendered += `${years}Y`;
  if (remainingMonths !== 0) rendered += `${remainingMonths}M`;
  if (days !== 0) rendered += `${days}D`;
  const totalNanos = BigInt(Math.trunc(seconds)) * BigInt(NANOS_PER_SECOND) + BigInt(Math.trunc(nanos));
  if (totalNanos !== 0n) {
    rendered += 'T';
    const billion = BigInt(NANOS_PER_SECOND);
    const wholeSeconds = totalNanos / billion;
    const fractionalNanos = totalNanos % billion;
    const hours = wholeSeconds / 3_600n;
    const afterHours = wholeSeconds % 3_600n;
    const minutes = afterHours / 60n;
    const secondNanos = (afterHours % 60n) * billion + fractionalNanos;
    if (hours !== 0n) rendered += `${hours}H`;
    if (minutes !== 0n) rendered += `${minutes}M`;
    if (secondNanos !== 0n) {
      const sign = secondNanos < 0n ? '-' : '';
      const absolute = secondNanos < 0n ? -secondNanos : secondNanos;
      const whole = absolute / billion;
      const rest = absolute % billion;
      rendered += rest === 0n ? `${sign}${whole}S` : `${sign}${whole}.${String(rest).padStart(9, '0').replace(/0+$/, '')}S`;
    }
  } else if (years === 0 && remainingMonths === 0 && days === 0) {
    rendered += 'T0S';
  }
  return rendered;
}

const num = (value: unknown): number | undefined => (typeof value === 'number' && Number.isFinite(value) ? value : undefined);

/**
 * Text for one typed temporal payload, or undefined when the payload does not have the shape the
 * query API sends for `kind`.
 */
export function formatTemporalPayload(kind: string, payload: unknown): string | undefined {
  if (kind === 'date') {
    const days = num(payload);
    return days === undefined ? undefined : formatDate(days);
  }
  if (!isRecord(payload)) return undefined;
  if (kind === 'time') {
    const nanos = num(payload.nanos);
    const offset = payload.offset_seconds;
    if (nanos === undefined || (offset !== null && offset !== undefined && num(offset) === undefined)) return undefined;
    return formatTime(nanos, num(offset));
  }
  if (kind === 'datetime') {
    const seconds = num(payload.seconds);
    const nanos = num(payload.nanos);
    const zone = payload.timezone;
    if (seconds === undefined || nanos === undefined || (zone !== null && zone !== undefined && typeof zone !== 'string')) {
      return undefined;
    }
    return formatDateTime(seconds, nanos, typeof zone === 'string' ? zone : null);
  }
  if (kind === 'duration') {
    const months = num(payload.months);
    const days = num(payload.days);
    const seconds = num(payload.seconds);
    const nanos = num(payload.nanos);
    if (months === undefined || days === undefined || seconds === undefined || nanos === undefined) return undefined;
    return formatDuration(months, days, seconds, nanos);
  }
  return undefined;
}
