/**
 * Small, dependency-free CSV reader and writer (RFC 4180 quoting, CRLF or LF line endings,
 * comma / semicolon / tab delimiters).
 */

const DELIMITERS = [",", ";", "\t"] as const;

/** Picks the delimiter that splits the first lines into the most consistent column count. */
export function detectDelimiter(text: string): string {
  const lines = text.split(/\r?\n/).filter((l) => l.trim()).slice(0, 10);
  let best: string = ",";
  let bestScore = -1;
  for (const d of DELIMITERS) {
    const counts = lines.map((l) => parseCsv(l, d)[0]?.length ?? 0);
    if (!counts.length || counts[0] < 2) continue;
    const consistent = counts.filter((c) => c === counts[0]).length;
    const score = consistent * 100 + counts[0];
    if (score > bestScore) {
      bestScore = score;
      best = d;
    }
  }
  return best;
}

/** Parses CSV text into rows of cells. Empty trailing lines are dropped. */
export function parseCsv(text: string, delimiter = detectDelimiter(text)): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  let i = 0;
  // Strip a UTF-8 byte-order mark, which spreadsheet apps often add.
  if (text.charCodeAt(0) === 0xfeff) i = 1;
  for (; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else quoted = false;
      } else cell += ch;
    } else if (ch === '"' && cell === "") {
      quoted = true;
    } else if (ch === delimiter) {
      row.push(cell);
      cell = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i += 1;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else cell += ch;
  }
  if (cell !== "" || row.length) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

const needsQuotes = (cell: string, delimiter: string) => cell.includes(delimiter) || /["\r\n]/.test(cell) || cell !== cell.trim();

export function toCsv(rows: readonly (readonly string[])[], delimiter = ","): string {
  return rows.map((r) => r.map((c) => (needsQuotes(c, delimiter) ? `"${c.replace(/"/g, '""')}"` : c)).join(delimiter)).join("\n") + "\n";
}

/** True when the first row looks like column names rather than data. */
export function looksLikeHeader(rows: readonly (readonly string[])[]): boolean {
  if (rows.length < 2) return false;
  const isNum = (s: string) => s.trim() !== "" && Number.isFinite(Number(s.trim()));
  const first = rows[0];
  const second = rows[1];
  // A header has text where the data below it has numbers, or only distinct non-numeric labels.
  if (first.some((c, j) => !isNum(c) && isNum(second[j] ?? ""))) return true;
  return first.every((c) => !isNum(c)) && new Set(first).size === first.length && rows.slice(1, 20).some((r) => r.some(isNum));
}
