"""Byte-level BPE and an explicit, shared training/inference chat format."""
import hashlib
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


class TextTokenizer:
    def __init__(self, path):
        self.path = Path(path)
        self.backend = Tokenizer.from_file(str(path))
        # Only conversation framing may insert role or stop IDs.
        self.backend.encode_special_tokens = True
        for token in SPECIAL:
            if self.backend.token_to_id(token) is None:
                raise ValueError(f"Tokenizer missing {token}")
        self.pad_id = self.id("<|pad|>")
        self.bos_id = self.id("<|bos|>")
        self.eos_id = self.id("<|eos|>")
        self.end_id = self.id("<|end|>")
        self.fingerprint = hashlib.sha256(self.path.read_bytes()).hexdigest()

    @property
    def vocab_size(self):
        return self.backend.get_vocab_size()

    def id(self, token):
        return self.backend.token_to_id(token)

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        return [item.ids for item in self.backend.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids):
        return self.backend.decode(ids, skip_special_tokens=True)

    def conversation(self, messages, generation_prompt=False):
        ids, mask = [self.bos_id], [0]
        for message in messages:
            role, content = message["role"], message["content"]
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                raise ValueError("Messages require system/user/assistant role and string content")
            ids.append(self.id(f"<|{role}|>"))
            mask.append(0)
            segment = self.encode(content) + [self.end_id]
            ids.extend(segment)
            mask.extend([int(role == "assistant")] * len(segment))
        if generation_prompt:
            ids.append(self.id("<|assistant|>"))
            mask.append(0)
        else:
            ids.append(self.eos_id)
            mask.append(int(bool(messages) and messages[-1]["role"] == "assistant"))
        return ids, mask


def train_tokenizer(texts, output, vocab_size=16384):
    if vocab_size < 256 + len(SPECIAL) or vocab_size > 65536:
        raise ValueError("Vocabulary must be between 263 and 65536 for uint16 storage")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL,
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tokenizer.train_from_iterator(texts, trainer)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    return TextTokenizer(output)
