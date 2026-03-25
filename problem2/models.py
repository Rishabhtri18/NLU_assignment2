import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Model 1 — Vanilla RNN
# -------------------------

class VanillaRNN(nn.Module):
    """
    Two-layer vanilla RNN with tanh activations.
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=256,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # Each character maps to a dense vector. padding_idx=0 means the
        # <PAD> token always produces a zero vector and gets no gradient.
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.rnn = nn.RNN(
            embed_dim, hidden_size, num_layers,
            batch_first=True,
            # nn.RNN only inserts dropout *between* layers, not after the
            # final one, so this is safe to set even with num_layers=2.
            dropout=dropout if num_layers > 1 else 0.0,
            nonlinearity='tanh',
        )

        self.drop = nn.Dropout(dropout)

        # Projects the hidden state at each timestep to a distribution
        # over the vocabulary. Xavier init keeps gradients stable early on.
        self.fc = nn.Linear(hidden_size, vocab_size)
        nn.init.uniform_(self.embed.weight, -0.1, 0.1)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x, hidden=None):
        """
        Forward pass over an entire sequence.
        """
        # Drop applied to embeddings acts as input noise, which helps
        # prevent the model from relying on any single character too heavily.
        embedded = self.drop(self.embed(x))             # (B, T, E)
        out, hidden = self.rnn(embedded, hidden)        # (B, T, H)
        logits = self.fc(self.drop(out))                # (B, T, V)
        return logits, hidden

    def _zero_hidden(self, device):
        # Separate helper so both forward() and generate() start from the
        # same clean state without duplicating the shape logic.
        return torch.zeros(self.num_layers, 1, self.hidden_size, device=device)

    def generate(self, sos_idx, eos_idx, max_len=20,
                 temperature=1.0, device='cpu', num_names=10):
        """
        Autoregressively sample one character at a time.
        Generation stops when the model emits EOS or max_len is reached.
        We generate one name at a time (batch size 1) to keep the loop
        logic simple throughput isn't a concern here.
        """
        self.eval()
        results = []
        with torch.no_grad():
            for _ in range(num_names):
                # inp is always (1, 1) — a single character index in a
                # batch of one. Keeping this shape consistent avoids the
                # squeeze/unsqueeze bugs that plagued earlier versions.
                inp    = torch.tensor([[sos_idx]], device=device)
                hidden = self._zero_hidden(device)
                chars  = []

                for _ in range(max_len):
                    logits, hidden = self.forward(inp, hidden)
                    # logits[0, 0] is the single (V,) vector for our one
                    # sequence at the current timestep.
                    probs    = F.softmax(logits[0, 0] / temperature, dim=-1)
                    next_idx = torch.multinomial(probs, 1).item()

                    if next_idx == eos_idx:
                        break
                    chars.append(next_idx)
                    inp = torch.tensor([[next_idx]], device=device)

                results.append(chars)
        return results

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# -----------------------------------
# Model 2 — Bidirectional LSTM
# -----------------------------------

class BidirectionalLSTM(nn.Module):
    """
    Single-layer BiLSTM for training; forward-only LSTM for generation.

    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=256,
                 num_layers=1, dropout=0.4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = 1  # fixed by design; see class docstring

        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Training LSTM — bidirectional, processes the full sequence at once
        self.blstm = nn.LSTM(
            embed_dim, hidden_size,
            num_layers=1, batch_first=True, bidirectional=True,
        )

        # Inference LSTM — unidirectional, weights copied from blstm after
        # training via prepare_for_generation()
        self.gen_lstm = nn.LSTM(
            embed_dim, hidden_size,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        self.drop = nn.Dropout(dropout)
        # Only maps the forward half (H dims, not 2H) so training and
        # generation use the exact same projection head.
        self.fc = nn.Linear(hidden_size, vocab_size)

        nn.init.uniform_(self.embed.weight, -0.1, 0.1)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x, hidden=None):
        """
        Training pass using the full BiLSTM.

        """
        emb = self.drop(self.embed(x))
        out, hidden = self.blstm(emb, hidden)
        fwd_out = out[:, :, :self.hidden_size]   # discard backward half
        return self.fc(self.drop(fwd_out)), hidden

    def prepare_for_generation(self):
        """
        Copy the forward-direction weights from blstm into gen_lstm.

        """
        with torch.no_grad():
            for name in ['weight_ih_l0', 'weight_hh_l0',
                         'bias_ih_l0',   'bias_hh_l0']:
                getattr(self.gen_lstm, name).data.copy_(
                    getattr(self.blstm, name).data
                )

    def _zero_hidden(self, device):
        # LSTM needs both hidden state h and cell state c, unlike RNN.
        h = torch.zeros(1, 1, self.hidden_size, device=device)
        c = torch.zeros(1, 1, self.hidden_size, device=device)
        return (h, c)

    def generate(self, sos_idx, eos_idx, max_len=20,
                 temperature=1.0, device='cpu', num_names=10):
        """
        Generation uses gen_lstm (forward-only) with the same fc head.
        inp stays (1, 1) throughout — see VanillaRNN.generate for context.
        """
        self.eval()
        results = []
        with torch.no_grad():
            for _ in range(num_names):
                inp    = torch.tensor([[sos_idx]], device=device)
                hidden = self._zero_hidden(device)
                chars  = []

                for _ in range(max_len):
                    emb         = self.drop(self.embed(inp))     # (1, 1, E)
                    out, hidden = self.gen_lstm(emb, hidden)     # (1, 1, H)
                    # out[0, 0] extracts the single hidden vector (H,)
                    logit       = self.fc(self.drop(out[0, 0]))  # (V,)
                    probs       = F.softmax(logit / temperature, dim=-1)
                    next_idx    = torch.multinomial(probs, 1).item()

                    if next_idx == eos_idx:
                        break
                    chars.append(next_idx)
                    inp = torch.tensor([[next_idx]], device=device)

                results.append(chars)
        return results

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ----------------------------------------
# Model 3 — RNN with Additive Attention
# ----------------------------------------

class AttentionRNN(nn.Module):
    """
    Vanilla RNNCell extended with Bahdanau additive attention over all
    previously generated hidden states.
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=256,
                 attn_dim=128, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = 1  # single RNNCell by design

        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # RNNCell processes one timestep at a time, which is necessary here
        # because attention over past states must happen *inside* the loop.
        # Using nn.RNN (which unrolls the full sequence in C++) would prevent
        # us from accessing intermediate hidden states mid-sequence.
        self.cell = nn.RNNCell(embed_dim, hidden_size)

        # The alignment network: W_q projects the current query (h_t),
        # W_k projects each key (past h_k), and v scores their combination.
        # Keeping attn_dim < hidden_size reduces the parameter count while
        # still giving the scoring function enough capacity.
        self.W_q = nn.Linear(hidden_size, attn_dim, bias=False)
        self.W_k = nn.Linear(hidden_size, attn_dim, bias=False)
        self.v   = nn.Linear(attn_dim, 1, bias=False)

        self.drop = nn.Dropout(dropout)
        # Input is [h_t || context], both of size H, so 2H total.
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

        nn.init.uniform_(self.embed.weight, -0.1, 0.1)
        nn.init.xavier_uniform_(self.fc.weight)

    def _attend(self, query, keys):
        """
        Compute context vector via soft attention.
        """
        q = self.W_q(query).unsqueeze(1)                   # (B, 1, A)
        k = self.W_k(keys)                                  # (B, t, A)
        scores  = self.v(torch.tanh(q + k))                # (B, t, 1)
        weights = torch.softmax(scores, dim=1)             # (B, t, 1)
        context = (weights * keys).sum(dim=1)              # (B, H)
        return context

    def forward(self, x, hidden=None):
        """
        Step through the sequence one character at a time, computing
        attention over the growing history at each step.
        """
        B, T   = x.size()
        device = x.device

        if hidden is None:
            hidden = torch.zeros(B, self.hidden_size, device=device)

        emb     = self.drop(self.embed(x))   # (B, T, E)
        logits  = []
        history = []  # grows from [] to [h_0, h_1, ..., h_{T-1}]

        for t in range(T):
            hidden = self.cell(emb[:, t, :], hidden)   # advance one step

            if history:
                keys    = torch.stack(history, dim=1)  # (B, t, H)
                context = self._attend(hidden, keys)
            else:
                context = torch.zeros_like(hidden)     # t=0: no history yet

            combined = torch.cat([hidden, context], dim=-1)   # (B, 2H)
            logits.append(self.fc(self.drop(combined)))        # (B, V)

            history.append(hidden.detach())

        return torch.stack(logits, dim=1), hidden   # (B, T, V)

    def _zero_hidden(self, device):
        return torch.zeros(1, self.hidden_size, device=device)

    def generate(self, sos_idx, eos_idx, max_len=20,
                 temperature=1.0, device='cpu', num_names=10):
        """
        Same attention logic as forward(), but one name at a time.
        """
        self.eval()
        results = []
        with torch.no_grad():
            for _ in range(num_names):
                hidden  = self._zero_hidden(device)
                inp     = torch.tensor([[sos_idx]], device=device)
                chars   = []
                history = []

                for _ in range(max_len):
                    # embed then strip the seq-length dimension for RNNCell
                    inp_t  = self.drop(self.embed(inp))[:, 0, :]   # (1, E)
                    hidden = self.cell(inp_t, hidden)               # (1, H)

                    if history:
                        keys    = torch.stack(history, dim=1)
                        context = self._attend(hidden, keys)
                    else:
                        context = torch.zeros_like(hidden)

                    combined = torch.cat([hidden, context], dim=-1)
                    logit    = self.fc(self.drop(combined))         # (1, V)
                    probs    = F.softmax(logit[0] / temperature, dim=-1)
                    next_idx = torch.multinomial(probs, 1).item()

                    if next_idx == eos_idx:
                        break
                    chars.append(next_idx)
                    inp = torch.tensor([[next_idx]], device=device)
                    history.append(hidden.detach())

                results.append(chars)
        return results

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
