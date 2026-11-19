/**
 * RFC 4180 CSV: fields containing a comma, a double quote, CR or LF are
 * wrapped in double quotes with embedded quotes doubled; records end in CRLF.
 * null and undefined become an empty field. Text that a spreadsheet would run
 * as a formula (leading = + - @ tab or CR) gets a leading apostrophe; numbers
 * are written as they are.
 */
const NEEDS_QUOTING = /[",\r\n]/;
const FORMULA_LEADERS = /^[=+\-@\t\r]/;
const RECORD_SEPARATOR = "\r\n";

export type CsvValue = string | number | boolean | null | undefined;

export function escapeCsvField(value: CsvValue): string {
  if (value === null || value === undefined) return "";
  const text = typeof value === "string" && FORMULA_LEADERS.test(value) ? `'${value}` : String(value);
  return NEEDS_QUOTING.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** `Row` is any object whose listed columns hold CSV-able values. */
export function toCsv<Row extends object>(columns: (keyof Row & string)[], rows: Row[]): string {
  const header = columns.map(escapeCsvField).join(",");
  const body = rows.map((row) => columns.map((column) => escapeCsvField(row[column] as CsvValue)).join(","));
  return [header, ...body].join(RECORD_SEPARATOR) + RECORD_SEPARATOR;
}
