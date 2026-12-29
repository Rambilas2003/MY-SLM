# Training data provenance

- Generated: 2026-12-04T11:19:21
- Source: https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt
- Source: https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt
- Dataset license: CDLA-Sharing-1.0 (roneneldan/TinyStories)
- Training slice: first 67,108,864 bytes of the training file (HTTP Range)
- Cleaning: dropped the <|endoftext|> story marker and the truncated final story; stories are joined by a blank line and are disjoint between train and valid.
- Train: 74,394 stories, 66,093,638 bytes -> data\train.txt
- Valid: 21,988 stories, 19,146,790 bytes -> data\valid.txt
