/**
 * Deterministic Uyghur Arabic (UEY / ug-Arab) -> Strict ULY 2008 (ug-Latn) converter.
 *
 * Pure ES module with zero dependencies, matching ``src/uyghur_script/transliterate.py`` 1-to-1:
 *  - Vowels: a, e, o, u, ö, ü, ë, i (never ä, é, ǒ)
 *  - Strict cluster disambiguation:
 *      ن+گ -> n'g   (vs ڭ -> ng)
 *      ن+غ -> n'gh  (vs ڭ+ھ -> ng'h)
 *      ڭ+ھ -> ng'h
 *      گ+ھ -> g'h   (vs غ -> gh)
 *      س+ھ -> s'h   (vs ش -> sh)
 *      ز+ھ -> z'h   (vs ژ -> zh)
 *  - Word-initial hamza (ئ) dropped; word-medial hiatus hamza before a vowel -> '
 *  - Arabic-script punctuation mapped to Latin equivalents: ، -> ,  ؟ -> ?  ؛ -> ;
 */

const UEY_VOWELS = new Set(["ا", "ە", "ى", "ې", "و", "ۇ", "ۆ", "ۈ"]);
const UEY_LETTERS = new Set([
  "ا", "ە", "ب", "پ", "ت", "ج", "چ", "خ", "د", "ر", "ز", "ژ",
  "س", "ش", "غ", "ف", "ق", "ك", "گ", "ڭ", "ل", "م", "ن", "ھ",
  "ئ", "و", "ۇ", "ۆ", "ۈ", "ۋ", "ې", "ى", "ي",
]);

const SINGLE_MAP = {
  "ا": "a",
  "ە": "e",
  "ب": "b",
  "پ": "p",
  "ت": "t",
  "ج": "j",
  "چ": "ch",
  "خ": "x",
  "د": "d",
  "ر": "r",
  "ز": "z",
  "ژ": "zh",
  "س": "s",
  "ش": "sh",
  "غ": "gh",
  "ف": "f",
  "ق": "q",
  "ك": "k",
  "گ": "g",
  "ڭ": "ng",
  "ل": "l",
  "م": "m",
  "ن": "n",
  "ھ": "h",
  "و": "o",
  "ۇ": "u",
  "ۆ": "ö",
  "ۈ": "ü",
  "ۋ": "w",
  "ې": "ë",
  "ى": "i",
  "ي": "y",
  "،": ",",
  "؟": "?",
  "؛": ";",
};

const INVISIBLE_RE = /[\u200c\u200d\u200e\u200f\u202a-\u202e\u0640\ufeff]/g;
const HARAKAT_RE = /[\u064b-\u065f\u0670]/g;

/**
 * Lightweight browser-side NFC + lookalike cleanup for UEY text.
 * @param {string} text
 * @returns {string}
 */
export function normalizeUeyBasic(text) {
  if (!text) return "";
  return String(text)
    .normalize("NFC")
    .replace(INVISIBLE_RE, "")
    .replace(HARAKAT_RE, "")
    .replace(/\u06cc/g, "\u0649") // Farsi Yeh -> Uyghur i (ى)
    .replace(/\u06a9/g, "\u0643") // Keheh -> Kaf (ك)
    .replace(/[\u06c0\u0629]/g, "\u06d5"); // Heh with Yeh / Teh Marbuta -> Ae (ە)
}

/**
 * Convert canonical Uyghur Arabic (UEY) text to Strict ULY 2008.
 * @param {string} text
 * @returns {string}
 */
export function ueyToUly(text) {
  const s = normalizeUeyBasic(text);
  const out = [];
  const n = s.length;

  for (let i = 0; i < n; ) {
    const ch = s[i];
    const prevIsLetter = i > 0 && UEY_LETTERS.has(s[i - 1]);

    if (ch === "ئ") {
      // Word-initial hamza is dropped; word-medial hiatus hamza before a vowel becomes '
      if (prevIsLetter && i + 1 < n && UEY_VOWELS.has(s[i + 1])) {
        out.push("'");
      }
      i += 1;
      continue;
    }

    if (i + 1 < n) {
      const nxt = s[i + 1];
      if (ch === "ن" && nxt === "گ") {
        out.push("n'g");
        i += 2;
        continue;
      }
      if (ch === "ن" && nxt === "غ") {
        out.push("n'gh");
        i += 2;
        continue;
      }
      if (ch === "ڭ" && nxt === "ھ") {
        out.push("ng'h");
        i += 2;
        continue;
      }
      if (ch === "گ" && nxt === "ھ") {
        out.push("g'h");
        i += 2;
        continue;
      }
      if (ch === "س" && nxt === "ھ") {
        out.push("s'h");
        i += 2;
        continue;
      }
      if (ch === "ز" && nxt === "ھ") {
        out.push("z'h");
        i += 2;
        continue;
      }
    }

    out.push(Object.prototype.hasOwnProperty.call(SINGLE_MAP, ch) ? SINGLE_MAP[ch] : ch);
    i += 1;
  }

  return out.join("");
}

export default ueyToUly;
