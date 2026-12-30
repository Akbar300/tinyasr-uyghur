# tinyasr-uyghur

Compact, offline, streaming Uyghur (`ug`) speech recognition pack (`ug.tzf.gz`) built on [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) and [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr).

## Google Drive Layout (for Colab L4 Training)

```text
MyDrive/tinyasr-uyghur/
├── raw/
│   └── 1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz
├── data/      # prepared manifests, Lhotse cuts, tokenizer
├── exp/       # checkpoints & logs for auto-resume
└── export/    # final ug.tzf.gz + eval reports
```
