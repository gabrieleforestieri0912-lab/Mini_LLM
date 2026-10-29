import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class FastLM:
    """Language model con embedding, realizzato con matrici NumPy (mini-batch)."""

    def __init__(self, vocab, context, emb_dim, hidden, seed=0):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.V, self.context, self.D = vocab, context, emb_dim
        self.E = r.uniform(-0.5, 0.5, (vocab, emb_dim))
        self.emb = self.E                      # alias: stessa matrice, per similarity()
        self.W1 = r.uniform(-0.5, 0.5, (context * emb_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = r.uniform(-0.5, 0.5, (hidden, vocab))
        self.b2 = np.zeros(vocab)

    def forward(self, idx):
        # idx: array (B, CONTEXT) di indici
        B = idx.shape[0]
        x = self.E[idx].reshape(B, -1)         # (B, CONTEXT*D)
        h = sigmoid(x @ self.W1 + self.b1)     # (B, H)
        logits = h @ self.W2 + self.b2         # (B, V)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        return x, h, p

    def train_batch(self, idx, target, lr):
        B = idx.shape[0]
        x, h, p = self.forward(idx)
        loss = -np.log(p[np.arange(B), target] + 1e-12).mean()

        d_logits = p
        d_logits[np.arange(B), target] -= 1    # probs - one_hot
        d_logits /= B                          # media sul batch
        dW2 = h.T @ d_logits
        db2 = d_logits.sum(axis=0)
        dz1 = (d_logits @ self.W2.T) * h * (1 - h)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        dx = dz1 @ self.W1.T                   # PRIMA di aggiornare W1

        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        # una parola ripetuta nel batch accumula tutti i suoi gradienti
        np.add.at(self.E, idx.reshape(-1), -lr * dx.reshape(-1, self.D))
        return loss

    def get_params(self):
        """Copia dei pesi correnti (per il checkpoint dell'early stopping)."""
        return {k: getattr(self, k).copy() for k in ("E", "W1", "b1", "W2", "b2")}

    def set_params(self, params):
        self.E = params["E"]
        self.emb = self.E
        self.W1 = params["W1"]
        self.b1 = params["b1"]
        self.W2 = params["W2"]
        self.b2 = params["b2"]

    def loss_sum(self, idx, target):
        _, _, p = self.forward(idx)
        return -np.log(p[np.arange(len(target)), target] + 1e-12).sum()

    def sample(self, idx, temperature=0.8, top_k=None):
        # idx: lista di CONTEXT indici (compatibile con generate)
        _, _, p = self.forward(np.array([idx]))
        pesi = p[0] ** (1 / temperature)
        if top_k:
            soglia = np.sort(pesi)[-top_k]
            pesi = np.where(pesi >= soglia, pesi, 0)
        return int(self.rng.choice(self.V, p=pesi / pesi.sum()))

    # --- salvataggio / caricamento pesi ---

    def save(self, path):
        np.savez_compressed(
            path, V=self.V, context=self.context, D=self.D,
            E=self.E, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
        )

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls(int(d["V"]), int(d["context"]), int(d["D"]), d["W1"].shape[1], seed=0)
        net.E = d["E"]
        net.emb = net.E
        net.W1 = d["W1"]
        net.b1 = d["b1"]
        net.W2 = d["W2"]
        net.b2 = d["b2"]
        return net


def to_xy(pairs):
    """Converte liste di coppie (contesto, target) in array (X, y) per NumPy."""
    X = np.array([c for c, _ in pairs], dtype=np.int64)
    y = np.array([t for _, t in pairs], dtype=np.int64)
    return X, y


def perplexity_fast(net, X, y):
    return float(np.exp(net.loss_sum(X, y) / len(y)))
