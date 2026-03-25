import torch
from torch.utils.data import Dataset, DataLoader


class CharVocab:
    """
    Bidirectional character <-> index mapping built from a list of names.
    Building from the actual data (rather than using a hardcoded alphabet)
    means the vocab automatically excludes characters that never appear,
    keeping it compact.
    """

    PAD, SOS, EOS = '<PAD>', '<SOS>', '<EOS>'

    def __init__(self, names):
        # Collect every unique character across all names, lower-cased.
        # Sorting ensures the mapping is deterministic across runs.
        chars  = sorted({c for n in names for c in n.lower()})
        tokens = [self.PAD, self.SOS, self.EOS] + chars

        self.ch2i = {c: i for i, c in enumerate(tokens)}
        self.i2ch = {i: c for i, c in enumerate(tokens)}
        self.vocab_size = len(tokens)

        # Fixed indices — models and training code reference these directly.
        self.PAD_IDX, self.SOS_IDX, self.EOS_IDX = 0, 1, 2

    def encode(self, name):
        """
        Convert a name string to a list of indices including SOS and EOS.
        Characters not in the vocab are silently skipped — in practice
        this only happens if a name contains digits or special characters.
        """
        ids  = [self.SOS_IDX]
        ids += [self.ch2i[c] for c in name.lower() if c in self.ch2i]
        ids += [self.EOS_IDX]
        return ids

    def decode(self, indices):
        """
        Convert a list of indices back to a name string.
        Stops at EOS and skips PAD/SOS tokens, so the output is just
        the bare name characters without any special token artifacts.
        """
        out = []
        for i in indices:
            if i == self.EOS_IDX:
                break
            if i in (self.PAD_IDX, self.SOS_IDX):
                continue
            ch = self.i2ch.get(i, '')
            if ch not in (self.PAD, self.SOS, self.EOS):
                out.append(ch)
        return ''.join(out)

    def __len__(self):
        return self.vocab_size

    def __repr__(self):
        return (f"CharVocab(vocab_size={self.vocab_size}, "
                f"PAD={self.PAD_IDX}, SOS={self.SOS_IDX}, EOS={self.EOS_IDX})")


class NameDataset(Dataset):
    """
    Converts a list of name strings into (input, target) tensor pairs
    suitable for teacher-forced sequence training.
    """

    def __init__(self, names, vocab):
        self.samples = []
        for name in names:
            enc = vocab.encode(name)
            # Need at least [SOS, one_char, EOS] = length 3 to form a valid pair
            if len(enc) < 3:
                continue
            self.samples.append((
                torch.tensor(enc[:-1], dtype=torch.long),   # input
                torch.tensor(enc[1:],  dtype=torch.long),   # target
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def _collate(batch):
    """
    Pad variable-length sequences to the same length within a batch.
    """
    inputs, targets = zip(*batch)
    max_len = max(t.size(0) for t in inputs)
    B = len(inputs)

    # Pre-fill with zeros (PAD_IDX) then overwrite with actual data
    inp_pad = torch.zeros(B, max_len, dtype=torch.long)
    tgt_pad = torch.zeros(B, max_len, dtype=torch.long)
    lens    = []

    for i, (inp, tgt) in enumerate(zip(inputs, targets)):
        L = inp.size(0)
        inp_pad[i, :L] = inp
        tgt_pad[i, :L] = tgt
        lens.append(L)

    return inp_pad, tgt_pad, lens


def load_names(path):
    """Read names from a text file, one per line, stripping whitespace."""
    with open(path, encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def make_loader(names, vocab, batch_size=32, shuffle=True):
    """Convenience wrapper around DataLoader with our custom collate function."""
    return DataLoader(
        NameDataset(names, vocab),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate,
    )
