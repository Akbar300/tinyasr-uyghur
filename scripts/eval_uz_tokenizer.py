#!/usr/bin/env python3
"""Quantitative audit & evaluation of TelegramMessenger/TinyASR `uz` tokenizer on Strict ULY 2008.

Usage:
    .venv/bin/python scripts/eval_uz_tokenizer.py [--json-out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import sentencepiece as spm

REPO_ROOT = Path(__file__).resolve().parent.parent
UZ_DIR = REPO_ROOT / "upstream" / "TinyASR" / "checkpoints" / "float32" / "uz"
UZ_TOK_DIR = UZ_DIR / "tokenizer"
V5TOK_DIR = REPO_ROOT / "upstream" / "TinyASR" / "train" / "support"

AUDIT_CHARS = [
    ("a", "ULY vowel"),
    ("e", "ULY vowel"),
    ("o", "ULY vowel"),
    ("u", "ULY vowel"),
    ("i", "ULY vowel"),
    ("ö", "ULY vowel (front rounded)"),
    ("ü", "ULY vowel (high front rounded)"),
    ("ë", "ULY vowel (close-mid front)"),
    ("Ö", "ULY vowel uppercase"),
    ("Ü", "ULY vowel uppercase"),
    ("Ë", "ULY vowel uppercase"),
    ("'", "ASCII apostrophe (disambiguation/hiatus)"),
    ("‘", "Left single quote U+2018"),
    ("’", "Right single quote U+2019"),
    ("ʻ", "Modifier letter turned comma U+02BB (Uzbek)"),
    ("ʼ", "Modifier letter apostrophe U+02BC (Uzbek)"),
    (",", "punct"),
    (".", "punct"),
    ("?", "punct"),
    ("!", "punct"),
    ("-", "punct"),
    ("«", "guillemet open"),
    ("»", "guillemet close"),
]

# 25 Strict ULY 2008 Uyghur sentences:
# - vowels: a, e, o, u, ö, ü, ë, i (plus sentence-initial Ö, Ü, Ë)
# - clusters: n'g vs ng, g'h vs gh, s'h vs sh
# - hiatus: sa'et, a'ile, mes'ul, mu'ellim, tebi'iy, jami'e
# - punctuation: . , ? ! - «»
ULY_2008_SENTENCES: list[tuple[str, str]] = [
    # 1-5: Vowel coverage & sentence-initial Ö, Ü, Ë
    ("vowel_lower", "yëngi kün bashlandi, öyümüzning ichide issiq chay bar."),
    ("vowel_init_Ö", "Özbekistan bilen Uyghurstan otturisidiki dostluq chongqur."),
    ("vowel_init_Ü", "Ürümchi shehiride bu yil qish bek soghuq boldi."),
    ("vowel_init_Ë", "Ëghir ishlarning hemmisini birlik bilen tügettuq."),
    ("vowel_all", "a, e, o, u, ö, ü, ë, i — bular uyghur yëziqidiki sekiz sozuq tawush."),
    # 6-10: n'g vs ng disambiguation
    ("cluster_ng_1", "bu kitab yëngi yëzilghan, ming türlük bilim bar."),
    ("cluster_ng_2", "ishinimiz bashlan'ghan chaghda kün'ge qarap mangduq."),
    ("cluster_ng_3", "yëngi kün'ge ötken chaghda, an'glash asan bolidu."),
    ("cluster_ng_4", "sözning menisini chüshinish üchün dersen'ge qatnashtim."),
    ("cluster_ng_5", "tang atqanda minglighan qushlar kün'ge qarap uchti."),
    # 11-15: g'h vs gh and s'h vs sh disambiguation
    ("cluster_gh_1", "uyghur xelqi qedimdin tartip tagh etrapida yashighan."),
    ("cluster_gh_2", "ishen'g'han adem sözide turidu, üzg'hen yipni ulaydu."),
    ("cluster_sh_1", "shinjangdiki ishlesh sharayiti kündin-kün'ge yaxshilanmaqta."),
    ("cluster_sh_2", "is'haq aka mes'hur yazghuchi bolup, köp kitab yazdi."),
    ("cluster_sh_3", "as'hablar we mes'hur alimlar bu mesilini muhakime qildi."),
    # 16-20: Vocalic hiatus apostrophes
    ("hiatus_1", "sa'et ikkide bizning a'ile üyimizge yighilidu."),
    ("hiatus_2", "mu'ellim bizge tebi'iy penlerni bek yaxshi ögetti."),
    ("hiatus_3", "bu ishning mes'uliyiti pütün jami'e üstige chüshidu."),
    ("hiatus_4", "a'ile ezaliri mes'ul kishi bilen sa'et üchte körüshti."),
    ("hiatus_5", "jami'ede tebi'iy bayliqlarni qoghdash bek muhim!"),
    # 21-25: Conversational & news with punctuation (. , ? ! - «»)
    ("conv_1", "yaxshimusiz? bügün hawa qandaq, sirtqa chiqamduq?"),
    ("conv_2", "«uyghur tili» namliq kitabni oqup chiqtim, bek qiziq iken!"),
    ("news_1", "bügünki xewerlerde: yëngi yuqiri-sür'etlik poyiz yolgha qoyuldi."),
    ("news_2", "bashliq mundaq dëdi: «biz bu pilanni üch ay ichide tamamlaymiz.»"),
    ("news_3", "qeshqer-xoten yolida köwrük yasash ishi ongushluq tügidi."),
]

# Native Uzbek Latin baseline sentences (same length/register)
UZBEK_LATIN_SENTENCES: list[tuple[str, str]] = [
    ("uz_1", "Bugun ob-havo juda yaxshi, sayrga chiqamizmi?"),
    ("uz_2", "Yangi kitobni o'qib chiqdim, unda ko'p qiziqarli ma'lumotlar bor."),
    ("uz_3", "O'zbekiston va qo'shni davlatlar o'rtasidagi do'stlik mustahkam."),
    ("uz_4", "Soat ikkida oilamiz bilan uchrashib, issiq choy ichamiz."),
    ("uz_5", "Muallim bizga tabiiy fanlarni juda yaxshi o'rgatdi."),
    ("uz_6", "«Toshkent» shahrida yangi ko'prik qurilishi muvaffaqiyatli tugadi!"),
    ("uz_7", "Ish boshlangan paytda hammamiz birgalikda harakat qildik."),
    ("uz_8", "Bu ishning mas'uliyati butun jamiyat zimmasiga tushadi."),
]


def ascii_degrade_uly(text: str) -> str:
    return (
        text.replace("ö", "o")
        .replace("ü", "u")
        .replace("ë", "e")
        .replace("Ö", "O")
        .replace("Ü", "U")
        .replace("Ë", "E")
    )


def audit_subtokenizer(name: str, model_path: Path) -> dict[str, Any]:
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    n = sp.get_piece_size()
    pieces = [sp.id_to_piece(i) for i in range(n)]
    piece_set = set(pieces)
    all_chars = set("".join(p for p in pieces if not p.startswith("<") or not p.endswith(">")))
    unk_id = sp.unk_id()

    char_report = {}
    for ch, desc in AUDIT_CHARS:
        ids = sp.encode(ch)
        has_exact_piece = ch in piece_set or ("\u2581" + ch) in piece_set
        in_any_piece = ch in all_chars
        maps_to_unk = unk_id in ids
        char_report[ch] = {
            "desc": desc,
            "codepoint": f"U+{ord(ch):04X}",
            "exact_piece": has_exact_piece,
            "in_any_piece": in_any_piece,
            "encode_ids": ids,
            "encode_pieces": [sp.id_to_piece(i) for i in ids],
            "maps_to_unk": maps_to_unk,
        }

    return {
        "name": name,
        "piece_size": n,
        "unk_id": unk_id,
        "char_report": char_report,
    }


def load_v5_uz_tokenizer():
    os.environ["V5_LANGS"] = "en,uz,uz_mix,uz_cyrillic"
    os.environ["V5_TOK_SIZE"] = "1024"
    os.environ.pop("V5_TOK_ALIAS", None)
    os.environ.pop("V5_OWN_PIECES", None)
    sys.path.insert(0, str(V5TOK_DIR))
    import importlib
    import v5tok  # type: ignore

    importlib.reload(v5tok)
    return v5tok.Tokenizer(str(UZ_TOK_DIR))


def eval_sentences_sp(sp: spm.SentencePieceProcessor, sentences: list[tuple[str, str]], transform=None) -> dict[str, Any]:
    unk_id = sp.unk_id()
    rows = []
    tot_tok = 0
    tot_words = 0
    tot_chars = 0
    n_unk_sents = 0
    for tag, orig in sentences:
        text = transform(orig) if transform else orig
        ids = sp.encode(text)
        pcs = [sp.id_to_piece(i) for i in ids]
        unk_count = ids.count(unk_id)
        if unk_count > 0:
            n_unk_sents += 1
        words = len(text.split())
        chars = len(text)
        tot_tok += len(ids)
        tot_words += words
        tot_chars += chars
        rows.append({
            "tag": tag,
            "text": text,
            "n_tokens": len(ids),
            "n_words": words,
            "n_chars": chars,
            "unk_count": unk_count,
            "tokens_per_word": round(len(ids) / words, 3),
            "tokens_per_char": round(len(ids) / chars, 3),
            "pieces": pcs,
        })
    return {
        "n_sentences": len(sentences),
        "n_unk_sentences": n_unk_sents,
        "unk_drop_rate": round(n_unk_sents / len(sentences), 4),
        "avg_tokens_per_word": round(tot_tok / tot_words, 3),
        "avg_tokens_per_char": round(tot_tok / tot_chars, 3),
        "total_tokens": tot_tok,
        "total_words": tot_words,
        "total_chars": tot_chars,
        "rows": rows,
    }


def eval_sentences_v5(tok, lang: str, sentences: list[tuple[str, str]], transform=None) -> dict[str, Any]:
    rows = []
    tot_tok = 0
    tot_words = 0
    tot_chars = 0
    n_unk_sents = 0
    for tag, orig in sentences:
        text = transform(orig) if transform else orig
        ids = tok.encode(text, lang)
        pcs = [tok.pieces[i] for i in ids]
        unk_count = ids.count(2)
        if unk_count > 0:
            n_unk_sents += 1
        words = len(text.split())
        chars = len(text)
        tot_tok += len(ids)
        tot_words += words
        tot_chars += chars
        rows.append({
            "tag": tag,
            "text": text,
            "n_tokens": len(ids),
            "n_words": words,
            "n_chars": chars,
            "unk_count": unk_count,
            "tokens_per_word": round(len(ids) / words, 3),
            "tokens_per_char": round(len(ids) / chars, 3),
            "pieces": pcs,
            "ids": ids,
        })
    return {
        "lang": lang,
        "n_sentences": len(sentences),
        "n_unk_sentences": n_unk_sents,
        "unk_drop_rate": round(n_unk_sents / len(sentences), 4),
        "avg_tokens_per_word": round(tot_tok / tot_words, 3),
        "avg_tokens_per_char": round(tot_tok / tot_chars, 3),
        "total_tokens": tot_tok,
        "total_words": tot_words,
        "total_chars": tot_chars,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save full JSON report")
    args = parser.parse_args()

    # 1. Global tokens.json audit
    tokens_json = json.loads((UZ_DIR / "tokens.json").read_text(encoding="utf-8"))
    global_joined = "".join(t for t in tokens_json if not (t.startswith("<") and t.endswith(">")))
    global_audit = {}
    for ch, desc in AUDIT_CHARS:
        matching_ids = [i for i, t in enumerate(tokens_json) if ch in t and not (t.startswith("<") and t.endswith(">"))]
        global_audit[ch] = {
            "desc": desc,
            "codepoint": f"U+{ord(ch):04X}",
            "exact_token": ch in tokens_json or ("\u2581" + ch) in tokens_json,
            "in_any_piece": ch in global_joined,
            "n_pieces_containing": len(matching_ids),
            "sample_pieces": [(i, tokens_json[i]) for i in matching_ids[:5]],
        }

    # 2. Sub-tokenizer audits
    sub_names = ["en", "uz", "uz_mix", "uz_cyrillic"]
    sub_audits = {}
    sub_sps = {}
    for name in sub_names:
        mp = UZ_TOK_DIR / name / "tokenizer.model"
        sub_audits[name] = audit_subtokenizer(name, mp)
        sub_sps[name] = spm.SentencePieceProcessor(model_file=str(mp))

    # 3. v5tok evaluation
    v5 = load_v5_uz_tokenizer()
    assert v5.vocab_size == len(tokens_json), (v5.vocab_size, len(tokens_json))

    results: dict[str, Any] = {
        "uz_tokens_json_len": len(tokens_json),
        "v5_vocab_size": v5.vocab_size,
        "global_tokens_json_audit": global_audit,
        "sub_tokenizer_audits": sub_audits,
        "sp_eval": {
            "uz_sp_on_uly_2008": eval_sentences_sp(sub_sps["uz"], ULY_2008_SENTENCES),
            "uz_sp_on_uly_ascii_degraded": eval_sentences_sp(sub_sps["uz"], ULY_2008_SENTENCES, ascii_degrade_uly),
            "uz_sp_on_uzbek_latin": eval_sentences_sp(sub_sps["uz"], UZBEK_LATIN_SENTENCES),
            "uz_mix_sp_on_uly_2008": eval_sentences_sp(sub_sps["uz_mix"], ULY_2008_SENTENCES),
            "uz_mix_sp_on_uly_ascii_degraded": eval_sentences_sp(sub_sps["uz_mix"], ULY_2008_SENTENCES, ascii_degrade_uly),
            "uz_mix_sp_on_uzbek_latin": eval_sentences_sp(sub_sps["uz_mix"], UZBEK_LATIN_SENTENCES),
        },
        "v5tok_eval": {
            "uz_v5_on_uly_2008": eval_sentences_v5(v5, "uz", ULY_2008_SENTENCES),
            "uz_v5_on_uly_ascii_degraded": eval_sentences_v5(v5, "uz", ULY_2008_SENTENCES, ascii_degrade_uly),
            "uz_v5_on_uzbek_latin": eval_sentences_v5(v5, "uz", UZBEK_LATIN_SENTENCES),
            "uz_mix_v5_on_uly_2008": eval_sentences_v5(v5, "uz_mix", ULY_2008_SENTENCES),
            "uz_mix_v5_on_uly_ascii_degraded": eval_sentences_v5(v5, "uz_mix", ULY_2008_SENTENCES, ascii_degrade_uly),
            "uz_mix_v5_on_uzbek_latin": eval_sentences_v5(v5, "uz_mix", UZBEK_LATIN_SENTENCES),
        },
    }

    # Print readable tables
    print(f"=== uz/tokens.json len={len(tokens_json)} (v5tok vocab_size={v5.vocab_size}) ===")
    print("\n--- Global uz/tokens.json Character Audit ---")
    print(f"{'ch':>3} {'cp':>7} {'exact':>5} {'any':>5} {'#pcs':>5}  samples")
    for ch, _ in AUDIT_CHARS:
        r = global_audit[ch]
        if ch in "aeoui,.?!-":
            continue
        print(f"{ch:>3} {r['codepoint']:>7} {str(r['exact_token']):>5} {str(r['in_any_piece']):>5} {r['n_pieces_containing']:>5}  {r['sample_pieces']}")

    print("\n--- Sub-tokenizer Character Audit (maps_to_unk) ---")
    print(f"{'ch':>3} {'cp':>7} | {'en':>6} {'uz':>6} {'uz_mix':>6} {'uz_cyr':>6}")
    for ch, _ in AUDIT_CHARS:
        if ch in "aeoui":
            continue
        vals = []
        for name in sub_names:
            cr = sub_audits[name]["char_report"][ch]
            vals.append("UNK" if cr["maps_to_unk"] else ("piece" if cr["in_any_piece"] else "ok?"))
        print(f"{ch:>3} U+{ord(ch):04X} | {vals[0]:>6} {vals[1]:>6} {vals[2]:>6} {vals[3]:>6}")

    print("\n--- Exact encode() for critical ULY chars in `uz` & `uz_mix` ---")
    for name in ["uz", "uz_mix", "en"]:
        print(f"  [{name}]")
        for ch in ["ö", "ü", "ë", "Ö", "Ü", "Ë", "'", "‘", "’", "ʻ", "ʼ", "«", "»"]:
            cr = sub_audits[name]["char_report"][ch]
            print(f"    {ch} ({cr['codepoint']}): ids={cr['encode_ids']} pcs={cr['encode_pieces']} unk={cr['maps_to_unk']}")

    print("\n--- Fertility & Silent-Drop Summary (v5tok: id==2 triggers silent drop) ---")
    print(f"{'eval_key':<34} {'unk_sents':>10} {'drop%':>7} {'tok/word':>9} {'tok/char':>9}")
    for k, v in results["v5tok_eval"].items():
        print(f"{k:<34} {v['n_unk_sentences']:>2}/{v['n_sentences']:<7} {v['unk_drop_rate']*100:>6.1f}% {v['avg_tokens_per_word']:>9.3f} {v['avg_tokens_per_char']:>9.3f}")

    print("\n--- Per-sentence v5tok (`lang=uz`) on 25 Strict ULY 2008 sentences ---")
    for r in results["v5tok_eval"]["uz_v5_on_uly_2008"]["rows"]:
        status = f"DROP({r['unk_count']} unk)" if r["unk_count"] > 0 else "OK"
        print(f"[{r['tag']:<13}] {status:<12} tok={r['n_tokens']:>2} t/w={r['tokens_per_word']:.2f} | {r['text']}")
        if r["unk_count"] > 0:
            print(f"    pieces: {r['pieces']}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
