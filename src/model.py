import torch
import torch.nn as nn


class LSTMCell(nn.Module):
    """
    Hand-rolled LSTM cell implementing the four gate equations from scratch.
    Uses only nn.Linear — no nn.LSTM shortcut.

    i = sigmoid(W_ii·x + W_hi·h)   input gate
    f = sigmoid(W_if·x + W_hf·h)   forget gate
    g = tanh   (W_ig·x + W_hg·h)   cell gate
    o = sigmoid(W_io·x + W_ho·h)   output gate
    c = f⊙c + i⊙g
    h = o⊙tanh(c)
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.linear_ih = nn.Linear(input_size,  4 * hidden_size)
        self.linear_hh = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        gates = self.linear_ih(x) + self.linear_hh(h)
        i, f, g, o = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class SentimentLSTM(nn.Module):
    """
    Sentiment classifier:
      Embedding → BiLSTM (custom cells) → MaxPool → Dropout → Linear
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int   = 128,
        hidden_size: int = 256,
        num_layers: int  = 2,
        num_classes: int = 2,
        dropout: float   = 0.4,
        pad_idx: int     = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        nn.init.xavier_uniform_(self.embedding.weight.data)
        self.embedding.weight.data[pad_idx].fill_(0)

        # Stacked bidirectional LSTM cells
        self.fw_cells = nn.ModuleList()
        self.bw_cells = nn.ModuleList()
        for layer in range(num_layers):
            in_size = embed_dim if layer == 0 else hidden_size * 2
            self.fw_cells.append(LSTMCell(in_size, hidden_size))
            self.bw_cells.append(LSTMCell(in_size, hidden_size))

        self.dropout  = nn.Dropout(dropout)
        self.fc       = nn.Linear(hidden_size * 2, num_classes)

    def _run_bilstm(
        self,
        x: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        B, T, D = x.shape
        device = x.device

        h_fw = torch.zeros(B, self.hidden_size, device=device)
        c_fw = torch.zeros(B, self.hidden_size, device=device)
        h_bw = torch.zeros(B, self.hidden_size, device=device)
        c_bw = torch.zeros(B, self.hidden_size, device=device)

        fw_out = []
        for t in range(T):
            h_fw, c_fw = self.fw_cells[layer_idx](x[:, t, :], (h_fw, c_fw))
            fw_out.append(h_fw.unsqueeze(1))

        bw_out = []
        for t in reversed(range(T)):
            h_bw, c_bw = self.bw_cells[layer_idx](x[:, t, :], (h_bw, c_bw))
            bw_out.insert(0, h_bw.unsqueeze(1))

        fw_seq = torch.cat(fw_out, dim=1)
        bw_seq = torch.cat(bw_out, dim=1)
        return torch.cat([fw_seq, bw_seq], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(x))

        out = emb
        for layer in range(self.num_layers):
            out = self._run_bilstm(out, layer)
            out = self.dropout(out)

        # Max-over-time pooling
        pooled, _ = out.max(dim=1)

        logits = self.fc(self.dropout(pooled))
        return logits
