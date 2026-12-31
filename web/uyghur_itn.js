// Zero-dependency deterministic Uyghur Inverse Text Normalization (ITN) for post-ASR output.
// Converts spoken Uyghur (UEY) cardinal/ordinal numbers, years, percentages, and punctuation
// spacing without corrupting ordinary prose words (e.g., standalone "بىر" or "يۈز").

const UNITS = Object.freeze({
  "نۆل": 0,
  "بىر": 1,
  "ئىككى": 2,
  "ئۈچ": 3,
  "تۆت": 4,
  "بەش": 5,
  "ئالتە": 6,
  "يەتتە": 7,
  "سەككىز": 8,
  "توققۇز": 9,
});

const TENS = Object.freeze({
  "ئون": 10,
  "يىگىرمە": 20,
  "ئوتتۇز": 30,
  "قىرىق": 40,
  "ئەللىك": 50,
  "ئاتمىش": 60,
  "يەتمىش": 70,
  "سەكسەن": 80,
  "توقسان": 90,
});

const SCALES = Object.freeze({
  "يۈز": 100,
  "مىڭ": 1000,
  "مىليون": 1000000,
  "مىليارد": 1000000000,
});

const ORDINAL_UNITS = Object.freeze({
  "بىرىنچى": 1,
  "ئىككىنچى": 2,
  "ئۈچىنچى": 3,
  "تۆتىنچى": 4,
  "بەشىنچى": 5,
  "ئالتىنچى": 6,
  "يەتتىنچى": 7,
  "سەككىزىنچى": 8,
  "توققۇزىنچى": 9,
});

const ORDINAL_TENS = Object.freeze({
  "ئونىنچى": 10,
  "يىگىرمىنچى": 20,
  "ئوتتۇزىنچى": 30,
  "قىرىقىنچى": 40,
  "ئەللىكىنچى": 50,
  "ئاتمىشىنچى": 60,
  "يەتمىشىنچى": 70,
  "سەكسىنىنچى": 80,
  "توقسىنىنچى": 90,
});

const ORDINAL_SCALES = Object.freeze({
  "يۈزىنچى": 100,
  "مىڭىنچى": 1000,
});

// Strict units where even single-word "بىر" / "يۈز" / "نۆل" is unambiguously numeric.
const STRICT_UNIT_AFTER = new Set([
  "دوللار", "يۈەن", "كوي", "ياۋرو",
  "مېتىر", "كىلومېتىر", "سانتىمېتىر", "مىللىمېتىر",
  "كىلوگرام", "گرام", "توننا", "لىتىر",
  "مىنۇت", "سېكۇنت", "گىرادۇس",
]);

// Broader numeric context nouns for single-word cardinals >= 2 (excludes "بىر" and "يۈز").
const BROAD_UNIT_AFTER = new Set([
  ...STRICT_UNIT_AFTER,
  "سائەت", "ياش", "ياشتا", "بەت", "نومۇر", "يىل", "يىلى", "ئاي", "كۈن",
]);

// Nouns that trigger single-word ordinal conversion (e.g. "بىرىنچى دەرس" -> "1-دەرس").
const ORDINAL_NOUN_AFTER = new Set([
  "ئەسىر", "ئەسىردە", "يىل", "يىلى", "يىللىق",
  "ئاي", "ئايدا", "كۈن", "كۈنى",
  "دەرس", "دەرىس", "بەت", "نومۇر", "ماددا", "باب", "قىسىم", "قەۋەت", "سىنىپ",
]);

const PREFIX_BEFORE_NUMBER = new Set(["سائەت", "نومۇر"]);

const LEAD_PUNCT_RE = /^([«"(\[]+)(.*)$/u;
const TRAIL_PUNCT_RE = /^(.*?)([،؟؛.!:»")\]]+)$/u;

function splitToken(raw) {
  let lead = "";
  let core = raw;
  let trail = "";
  const lm = LEAD_PUNCT_RE.exec(core);
  if (lm) {
    lead = lm[1];
    core = lm[2];
  }
  const tm = TRAIL_PUNCT_RE.exec(core);
  if (tm && tm[1].length > 0) {
    core = tm[1];
    trail = tm[2];
  }
  return { raw, lead, core, trail };
}

function hasOwn(obj, key) {
  return Object.prototype.hasOwnProperty.call(obj, key);
}

/**
 * Parse a valid Uyghur spoken number starting at `tokens[start]`.
 * Enforces strictly descending place values within each <1000 group and across scales
 * so adjacent unrelated numbers (e.g. "بىر ئىككى") are never summed.
 */
function parseUyghurNumber(tokens, start) {
  const first = tokens[start];
  if (!first || !first.core) return null;

  // Standalone "نۆل" (0) never combines with other number words.
  if (first.core === "نۆل") {
    return { value: 0, end: start + 1, isOrdinal: false };
  }

  let total = 0;
  let group = 0;
  let lastScale = Infinity; // tracks 1e9 > 1e6 > 1e3
  let seenHundred = false;
  let seenTens = false;
  let seenUnit = false;
  let isOrdinal = false;
  let i = start;

  while (i < tokens.length) {
    const tok = tokens[i];
    // Leading punctuation can only appear on the first token of a number phrase.
    if (i > start && tok.lead) break;
    const w = tok.core;

    if (hasOwn(UNITS, w) && w !== "نۆل") {
      if (seenUnit) break;
      group += UNITS[w];
      seenUnit = true;
    } else if (hasOwn(TENS, w)) {
      if (seenTens || seenUnit) break;
      group += TENS[w];
      seenTens = true;
    } else if (w === "يۈز") {
      if (seenHundred || seenTens) break;
      group = (seenUnit ? group : 1) * 100;
      seenHundred = true;
      seenUnit = false;
    } else if (hasOwn(SCALES, w)) {
      const scale = SCALES[w];
      if (scale >= lastScale) break;
      const mult = (seenHundred || seenTens || seenUnit) ? group : 1;
      total += mult * scale;
      group = 0;
      lastScale = scale;
      seenHundred = false;
      seenTens = false;
      seenUnit = false;
    } else if (hasOwn(ORDINAL_UNITS, w)) {
      if (seenUnit) break;
      group += ORDINAL_UNITS[w];
      isOrdinal = true;
      i += 1;
      break;
    } else if (hasOwn(ORDINAL_TENS, w)) {
      if (seenTens || seenUnit) break;
      group += ORDINAL_TENS[w];
      isOrdinal = true;
      i += 1;
      break;
    } else if (w === "يۈزىنچى") {
      if (seenHundred || seenTens) break;
      group = (seenUnit ? group : 1) * 100;
      isOrdinal = true;
      i += 1;
      break;
    } else if (w === "مىڭىنچى") {
      if (1000 >= lastScale) break;
      const mult = (seenHundred || seenTens || seenUnit) ? group : 1;
      total += mult * 1000;
      group = 0;
      isOrdinal = true;
      i += 1;
      break;
    } else {
      break;
    }

    i += 1;
    // Trailing punctuation terminates the number phrase cleanly.
    if (tok.trail) break;
  }

  if (i === start) return null;
  return { value: total + group, end: i, isOrdinal };
}

/**
 * Clean spacing around Uyghur/Latin punctuation and guillemets (`«»`) while preserving newlines.
 */
export function normalizePunctuationSpacing(text) {
  if (!text) return "";
  return String(text)
    .split("\n")
    .map(line => {
      let s = line.replace(/[ \t]+/g, " ").trim();
      // Remove spaces before closing punctuation.
      s = s.replace(/ +([،؟؛.!:»)\]])/g, "$1");
      // Remove spaces right after opening guillemet / brackets.
      s = s.replace(/([«(\[]) +/g, "$1");
      // Ensure single space after clause/sentence punctuation when followed by word/digit/opening quote,
      // while preserving decimals (3.5) and ellipses (...).
      s = s.replace(/([،؟؛!:])([^\s،؟؛.!:»)\]"'\-])/gu, "$1 $2");
      s = s.replace(/(?<!\d)\.([^\s.،؟؛!:»)\]"'\d\-])/gu, ". $1");
      return s;
    })
    .join("\n");
}

function normalizeLine(line) {
  const trimmed = line.trim();
  if (!trimmed) return "";
  const tokens = trimmed.split(/[ \t]+/).map(splitToken);
  const out = [];

  for (let i = 0; i < tokens.length; ) {
    const parsed = parseUyghurNumber(tokens, i);
    if (!parsed) {
      out.push(tokens[i].raw);
      i += 1;
      continue;
    }

    const { value, end, isOrdinal } = parsed;
    const len = end - i;
    const firstTok = tokens[i];
    const lastTok = tokens[end - 1];
    const prevCore = i > 0 ? tokens[i - 1].core : "";
    const nextTok = end < tokens.length ? tokens[end] : null;
    const nextCore = nextTok && !lastTok.trail && !nextTok.lead ? nextTok.core : "";

    // Case 1: Percentage ("<number> پىرسەنت" -> "<digits>%")
    if (!isOrdinal && nextCore === "پىرسەنت") {
      out.push(`${firstTok.lead}${value}%${nextTok.trail}`);
      i = end + 1;
      continue;
    }

    // Case 2: Ordinal ("يىگىرمە بىرىنچى ئەسىر" -> "21-ئەسىر", "بىرىنچى دەرس" -> "1-دەرس")
    if (isOrdinal) {
      const shouldConvertOrdinal = len >= 2 || (nextCore && ORDINAL_NOUN_AFTER.has(nextCore));
      if (shouldConvertOrdinal) {
        if (nextTok && !lastTok.trail && !nextTok.lead) {
          out.push(`${firstTok.lead}${value}-${nextTok.raw}`);
          i = end + 1;
        } else {
          out.push(`${firstTok.lead}${value}-${lastTok.trail}`);
          i = end;
        }
        continue;
      }
      out.push(tokens[i].raw);
      i += 1;
      continue;
    }

    // Case 3: Compound cardinal (>= 2 number tokens, e.g. "ئىككى مىڭ يىگىرمە ئالتە" -> "2026")
    if (len >= 2) {
      out.push(`${firstTok.lead}${value}${lastTok.trail}`);
      i = end;
      continue;
    }

    // Case 4: Single-word cardinal — only convert in explicit numeric context to protect prose.
    const w = firstTok.core;
    let convertSingle = false;
    if (w === "بىر") {
      convertSingle =
        (!firstTok.lead && prevCore === "سائەت") ||
        (nextCore !== "" && STRICT_UNIT_AFTER.has(nextCore));
    } else if (w === "يۈز" || w === "نۆل") {
      convertSingle = nextCore !== "" && STRICT_UNIT_AFTER.has(nextCore);
    } else {
      convertSingle =
        (!firstTok.lead && PREFIX_BEFORE_NUMBER.has(prevCore)) ||
        (nextCore !== "" && BROAD_UNIT_AFTER.has(nextCore));
    }

    if (convertSingle) {
      out.push(`${firstTok.lead}${value}${lastTok.trail}`);
      i = end;
    } else {
      out.push(tokens[i].raw);
      i += 1;
    }
  }

  return out.join(" ");
}

/**
 * Apply deterministic Uyghur Inverse Text Normalization (ITN) to UEY text.
 * Preserves paragraphs (`\n`) and never corrupts standalone prose words like "بىر" or "يۈز".
 */
export function normalizeUyghurItn(text) {
  if (!text) return "";
  const lines = String(text).split("\n").map(normalizeLine);
  return normalizePunctuationSpacing(lines.join("\n"));
}
