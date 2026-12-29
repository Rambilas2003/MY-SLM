"""Train a custom BPE tokenizer and load it consistently across scripts."""
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers

SPECIAL = ['[PAD]', '[BOS]', '[EOS]', '[UNK]']

def train_tokenizer(input_file='data/sample.txt', output_file='tokenizer.json', vocab_size=8192):
    if not Path(input_file).exists():
        raise FileNotFoundError(f'Dataset not found: {input_file}')
    tokenizer = Tokenizer(models.BPE(unk_token='[UNK]'))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train([str(input_file)], trainer=trainer)
    tokenizer.save(str(output_file))
    return tokenizer

def load_tokenizer(path='tokenizer.json'):
    return Tokenizer.from_file(path)

if __name__ == '__main__':
    tok = train_tokenizer()
    print('Tokenizer trained. Actual vocab size:', tok.get_vocab_size(), '/ model capacity: 8192')
    text = 'Hello, I am StoryRAM.'
    ids = tok.encode(text).ids
    print('IDs:', ids)
    print('Round trip:', tok.decode(ids))
