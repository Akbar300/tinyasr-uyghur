# Where this project stands

Last updated: 1 January 2027, 7:26 PM ET. Plain summary first; technical detail is in [HANDOFF.md](HANDOFF.md).

## The end goal
**A small Uyghur speech recognizer that runs on the listener's own phone or computer, offline and private, and that
anyone can use for free.** Its first home is Ana Til (anatil.app), where it can:
1. light up each word as a clip says it (live);
2. listen to a learner read aloud and show which words they said (hidden trial page);
3. turn live speech into Uyghur text (test page).

## We are done when
- [x] It reads clear Uyghur speech well (under 2% of letters wrong on Common Voice sentences)
- [x] It is small enough for a phone (about 36 MB) and runs in the browser
- [ ] Everyday conversation is good. This is the weakest part: about 1 letter in 4 or 5 is still wrong
- [ ] Live dictation finishes a sentence quickly (now about 1.7 s after you stop). With the 1.6 s fallback cap, v2.2e gets 0.60 s on read sentences and 1.68 s on conversation (never slower than today); ready to deploy to `asr-test.html`
- [ ] People have tried it by voice on real phones, children included
- [ ] The model is published for others, with credits and a score card

## What we have tried
Letters wrong, lower is better. "New conversations" are recordings 2 and 4, which no model trained on.

| Version | What changed | Common Voice | Noisy speech | New conversations | Kept? |
|---|---|---|---|---|---|
| v1.1 | Room echo and noise added | 2.65% | 14.88% | not listed | replaced |
| v2.0 | More speech, labelled by other models | 1.88% | 12.57% | not listed | replaced; some proverb clips had wrong labels |
| v2.1 | Bad labels removed, more speakers | 1.69% | 11.56% | not listed | replaced |
| v2.2 | Dictionary words, unseen sentences | 1.62% | 11.42% | 25.6% | replaced |
| **v2.2c** | **49 minutes of human-transcribed conversation** | **1.65%** | **11.01%** | **22.1%** | **Yes, the default now** |
| v2.3p | 3.1 hours of podcasts, labelled by models | 1.66% | 10.99% | about 21.8%, could be chance | No clear gain, not published |

**What we learned:** 49 minutes with real human transcripts helped far more than 3.1 hours labelled by computer.

## Live in Ana Til
- Word-by-word highlighting on 2,877 clips. Nobody downloads the speech model for it, only a small timing file.
- `read-aloud.html`: hidden trial for reading proverbs and Talk scenes aloud.
- `asr-test.html`: hidden test page for live speech, with v2.2c as the default.

## Latest result: the sentence-end add-on (v2.2e) with 1.6 s cap, ready to deploy
Typical wait after the speaker stops (Drive `export/compare/eou_head_cap16.json`):

| | v2.2c now | v2.2e (3 s fallback) | **v2.2e (1.6 s cap)** |
|---|---|---|---|
| Read sentences (300 clips) | 1.72 s (0% under 0.8 s) | 0.60 s (19% over 2.5 s) | **0.60 s (81% under 0.8 s, 0% over 2.5 s)** |
| Everyday conversation (163 clips) | 1.72 s (p90 1.80 s) | 3.08 s (worse, 71% over 2.5 s) | **1.68 s (p90 1.80 s, 27.6% under 0.8 s)** |

Words are recognized as well as before (0 regressions across all 8 suites). Capping the engine's "not done" fallback silence wait at 1.6 s (`src/session.rs`, `web/dkaraush_tinyasr_eou_cap16.patch`) keeps the fast 0.60 s read-sentence finish while ensuring conversation is never slower than `v2.2c`. Only minor trade-off: `sentences_per_clip` on conversation ticked up slightly (`1.025 -> 1.074`, ~8 clips out of 163).

## Next, in order
1. Deploy the capped WASM binaries (`Drive/export/wasm_cap16/`) + `v2.2e` (`Drive/export/v2.2e/ug_v2.2e.tzf.gz`) to `media.anatil.app/asr/` and `anatil.app/asr-test.html`.
2. Try dictation and read-aloud by voice on a real phone.
3. Get more human-transcribed conversation. It is the best known way to fix the weakest part.
4. Later: v3.0, a much larger teacher model, with English words inside Uyghur. Needs 200 to 400 hours of speech we may use.

On hold: relabelling the rest of the podcasts (`scripts/launch_podcast_round2.py` is written but never run).

## Decisions to remember
- No long hand-checking. Use automatic checks and ask for a few spot checks at most.
- A new version replaces the old one only if it scores better with nothing getting worse.
- Conversations 2 and 4 are for testing only. Never train on them.
- Speech data needs permission: the conversation speakers and the podcast owners have agreed to a public model.
- No AI-generated voices in the training data, only real people.
- Switch the Colab machine off when a run ends. Each new machine needs one Google Drive approval.

## Where things are
| What | Where |
|---|---|
| Training code | this repository |
| Audio, checkpoints, models, scores | Google Drive, `MyDrive/tinyasr-uyghur/` |
| Models the website uses | `media.anatil.app/asr/` |
| Website code | the `anatil-studio` repository |
| Full scores | Drive, `export/compare/compare.json` |

**Update this page whenever a run ends, a model is published or a decision changes.**
