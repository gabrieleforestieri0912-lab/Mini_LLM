import json
import math
import random
from collections import namedtuple

from network import Network
from neuron import CROSS_ENTROPY, SIGMOID, SOFTMAX

CONTEXT = 2
START = "<inizio>"
END = "<fine>"
SENTENCES_PATH = "data/sentences.json"

Corpus = namedtuple("Corpus", ["words", "word_to_idx", "train", "val"])


class EmbeddingNetwork(Network):
    """Rete con embedding: l'input è la concatenazione degli embedding delle parole di contesto."""

    def __init__(self, vocab_size, context, emb_dim, hidden):
        super().__init__(
            [hidden, vocab_size],
            n_input=context * emb_dim,
            activations=[SIGMOID, SOFTMAX],
            loss=CROSS_ENTROPY,
        )
        self.emb_dim = emb_dim
        # pesi centrati sullo zero
        for layer in self.layers:
            for neuron in layer:
                neuron.weights = [random.uniform(-0.5, 0.5) for _ in neuron.weights]
        self.emb = [[random.uniform(-0.5, 0.5) for _ in range(emb_dim)] for _ in range(vocab_size)]

    def embed(self, idx):
        x = []
        for i in idx:
            x += self.emb[i]
        return x

    def forward(self, idx):
        return super().forward(self.embed(idx))

    def nll(self, idx, target_idx):
        return -math.log(self.forward(idx)[target_idx] + 1e-12)

    def train_step_network(self, idx, target_idx, learning_rate):
        grads, _, loss_value = self._backprop(idx, target_idx)

        # gradiente rispetto all'input (calcolato coi pesi prima dell'aggiornamento)
        n_in = len(self.layers[0][0].weights)
        grad_x = [sum(grads[n] * n.weights[k] for n in self.layers[0]) for k in range(n_in)]

        for layer in self.layers:
            for neuron in layer:
                g = grads[neuron]
                for k, x in enumerate(neuron.last_input):
                    neuron.weights[k] -= learning_rate * g * x
                neuron.bias -= learning_rate * g

        for pos, w in enumerate(idx):
            for d in range(self.emb_dim):
                self.emb[w][d] -= learning_rate * grad_x[pos * self.emb_dim + d]

        return loss_value

    def predict(self, idx):
        probs = self.forward(idx)
        return probs.index(max(probs))

    def sample(self, idx, temperature=0.8):
        probs = self.forward(idx)
        pesi = [p ** (1 / temperature) for p in probs]
        return random.choices(range(len(probs)), weights=pesi)[0]

    # --- salvataggio / caricamento (include gli embedding) ---

    def to_dict(self):
        data = super().to_dict()
        data["emb_dim"] = self.emb_dim
        data["emb"] = self.emb
        return data

    @classmethod
    def from_dict(cls, data):
        emb_dim = data["emb_dim"]
        context = data["n_input"] // emb_dim
        net = cls(len(data["emb"]), context, emb_dim, data["architecture"][0])
        net._apply_state(data)
        net.emb = data["emb"]
        return net


def build_pairs(sents, word_to_idx):
    """Coppie (contesto, parola successiva) per il language model a n-grammi."""
    out = []
    for s in sents:
        toks = [START] * CONTEXT + s.split() + [END]
        for i in range(CONTEXT, len(toks)):
            ctx = [word_to_idx[w] for w in toks[i - CONTEXT:i]]
            out.append((ctx, word_to_idx[toks[i]]))
    return out


def load_corpus(path=SENTENCES_PATH):
    """Legge il corpus, costruisce il vocabolario e lo split train/validation."""
    with open(path, "r") as file:
        sentences = json.load(file)["sentences"]

    words = sorted({w for s in sentences for w in s.split()} | {START, END})
    word_to_idx = {w: i for i, w in enumerate(words)}

    random.seed(42)
    random.shuffle(sentences)
    cut = int(len(sentences) * 0.85)

    return Corpus(
        words=words,
        word_to_idx=word_to_idx,
        train=build_pairs(sentences[:cut], word_to_idx),
        val=build_pairs(sentences[cut:], word_to_idx),
    )


def perplexity(net, pairs):
    return math.exp(sum(net.nll(i, t) for i, t in pairs) / len(pairs))


def similarity(net, corpus, a, b):
    va, vb = net.emb[corpus.word_to_idx[a]], net.emb[corpus.word_to_idx[b]]
    dot = sum(x * y for x, y in zip(va, vb))
    return float(dot / (math.sqrt(sum(x * x for x in va)) * math.sqrt(sum(y * y for y in vb))))


def generate(net, corpus, start="", length=10, temperature=0.8, top_k=None):
    sentence = start.split()
    foreign = [w for w in sentence if w not in corpus.word_to_idx]
    if foreign:
        return f"(parole non presenti nel corpus: {', '.join(foreign)})"

    for _ in range(length - len(sentence)):
        ctx = ([START] * CONTEXT + sentence)[-CONTEXT:]
        idx = [corpus.word_to_idx[w] for w in ctx]
        if top_k is None:
            word = corpus.words[net.sample(idx, temperature)]
        else:
            word = corpus.words[net.sample(idx, temperature, top_k)]
        if word == END:
            break
        sentence.append(word)
    return " ".join(sentence)
