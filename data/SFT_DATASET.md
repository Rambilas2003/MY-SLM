# SFT data provenance

- Generated: 2026-12-05T13:13:30
- Source: https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-train.txt
- Source: https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-valid.txt
- Dataset license: CDLA-Sharing-1.0 (roneneldan/TinyStoriesInstruct)
- Training slice: first 134,217,728 bytes (HTTP Range)
- Cleaning: split on <|endoftext|>, dropped the truncated final example, parsed Summary/Words/Features into instruction fields and Story into the response.
- Train: 113,535 examples, 112,889,022 bytes -> data\sft_train.jsonl
- Valid: 23,005 examples, 22,489,851 bytes -> data\sft_valid.jsonl
