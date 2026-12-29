# SFT data provenance

- Generated: 2026-12-19T15:21:57
- Source: https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-train.txt
- Source: https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-valid.txt
- Dataset license: CDLA-Sharing-1.0 (roneneldan/TinyStoriesInstruct)
- Training slice: first 134,217,728 bytes (HTTP Range)
- Cleaning: split on <|endoftext|>, dropped the truncated final example, parsed Summary/Words/Features into instruction fields and Story into the response.
- Train: 113,535 examples, 108,211,590 bytes -> data\clean\sft_train.jsonl
- Valid: 23,005 examples, 21,552,969 bytes -> data\clean\sft_valid.jsonl
