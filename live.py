import json
import os
import random
import sys
import time
from itertools import product

import numpy as np

from fast import FastLM, perplexity_fast, to_xy
from network import Network
from neuron import Neuron
from sentences import (
    CONTEXT,
    EmbeddingNetwork,
    generate,
    load_corpus,
    perplexity,
    similarity,
)

epoche = 10000
learning_rate = 0.5
architecture_network = [2, 1]

# sezione frasi (NumPy, mini-batch)
EMB_DIM = 12
HIDDEN = 48
BATCH = 32
epoche_frasi = 300
lr_frasi = 0.5
# versione a mano (esempio singolo): lr più piccolo perché il gradiente non è mediato
lr_frasi_manuale = 0.1


def print_separator(title):
    print(f"\n{title}")


def load_logic_ports(path="data/dataset.json"):
    with open(path, "r") as file:
        return json.load(file)


def model_path(name):
    return os.path.join("data", name)


def train_neuron(neuron, dataset, epochs, lr):
    for e in range(epochs):
        err = sum(neuron.train_step(i, t, lr) for i, t in dataset)
        if e % 2000 == 0:
            print(f"  Epoca {e:5d} | Errore: {err / len(dataset):.6f}")


def test_neuron(neuron, dataset):
    print("\nRisultati finali:")
    for inputs, target in dataset:
        out = neuron.forward(inputs)
        print(f"  {inputs} -> {out:.4f} (atteso {target})")


def train_network(net, dataset, epochs, lr):
    for e in range(epochs):
        err = sum(net.train_step_network(i, t, lr) for i, t in dataset)
        if e % 2000 == 0:
            print(f"  Epoca {e:5d} | Errore: {err / len(dataset):.6f}")


def test_network(net, dataset):
    print("\nRisultati finali:")
    for inputs, target in dataset:
        out = net.forward(inputs)
        print(f"  {inputs} -> {out:.4f} (atteso {target})")


def load_or_train_network(arch, n_input, dataset, epochs, lr, path):
    """Carica i pesi dal JSON se esistono, altrimenti addestra la rete e li salva."""
    if os.path.exists(path):
        print(f"  (pesi caricati da {path})")
        return Network.load(path)
    net = Network(arch, n_input=n_input)
    train_network(net, dataset, epochs, lr)
    net.save(path)
    print(f"  (pesi salvati in {path})")
    return net


def load_or_train_sentences_net(corpus, emb_dim, hidden, epochs, lr, path):
    """Carica il modello delle frasi se esiste, altrimenti lo addestra e lo salva."""
    if os.path.exists(path):
        print(f"  (pesi caricati da {path})")
        return EmbeddingNetwork.load(path)

    net_s = EmbeddingNetwork(len(corpus.words), CONTEXT, emb_dim, hidden)
    for e in range(epochs):
        random.shuffle(corpus.train)
        err = sum(net_s.train_step_network(i, t, lr) for i, t in corpus.train)
        if e % 50 == 0:
            print(f" Epoca {e:4d}\nError: {err / len(corpus.train):.6f}"
                  f" | train ppl: {perplexity(net_s, corpus.train):.2f}"
                  f" | val ppl: {perplexity(net_s, corpus.val)}")
    net_s.save(path)
    print(f"  (pesi salvati in {path})")
    return net_s


def build_dataset(func, n_input):
    return [(list(bits), func(*bits)) for bits in product([0, 1], repeat=n_input)]


def circuiti():
    data_2 = build_dataset(lambda a, b: int((a or b) and (not a or not b)), 2)
    data_3 = build_dataset(lambda a, b, c: int((a or b) and (b or c)), 3)

    print_separator("CIRCUITO A 2 INGRESSI: (a + b) * (!a + !b)")
    net_2 = load_or_train_network(
        [3, 1], 2, data_2, epoche, learning_rate, model_path("network_circuito2.json")
    )
    test_network(net_2, data_2)

    print_separator("CIRCUITO A 3 INGRESSI: (a + b) * (b + c)")
    net_3 = load_or_train_network(
        [3, 1], 3, data_3, epoche, learning_rate, model_path("network_circuito3.json")
    )
    test_network(net_3, data_3)


def porte_logiche(logic_ports):
    # 1. Test singolo neurone su porte linearmente separabili (AND, OR)
    for name in ["AND", "OR"]:
        print_separator(f"SINGOLO NEURONE: PORTA {name}")
        neuron = Neuron(2)
        train_neuron(neuron, logic_ports[name], epoche, learning_rate)
        test_neuron(neuron, logic_ports[name])

    # 2. Test rete neurale su XOR e XNOR
    for name in ["XOR", "XNOR"]:
        print_separator(f"RETE NEURALE: PORTA {name}")
        net = load_or_train_network(
            architecture_network, 2, logic_ports[name], epoche, learning_rate,
            model_path(f"network_{name.lower()}.json"),
        )
        test_network(net, logic_ports[name])


def frasi():
    print_separator("GENERAZIONE FRASI (NumPy, mini-batch)")

    corpus = load_corpus()
    X_tr, y_tr = to_xy(corpus.train)
    X_va, y_va = to_xy(corpus.val)

    path = model_path("fast_frasi.npz")
    t0 = time.perf_counter()
    if os.path.exists(path):
        net_s = FastLM.load(path)
        print(f"  (pesi caricati da {path})")
    else:
        net_s = FastLM(len(corpus.words), CONTEXT, EMB_DIM, HIDDEN, seed=0)
        rng = np.random.default_rng(1)
        best_params, best_val, best_epoca = None, float("inf"), 0
        for e in range(epoche_frasi):
            perm = rng.permutation(len(X_tr))
            for s in range(0, len(perm), BATCH):
                b = perm[s:s + BATCH]
                net_s.train_batch(X_tr[b], y_tr[b], lr_frasi)
            val = perplexity_fast(net_s, X_va, y_va)
            if val < best_val:
                best_val, best_epoca = val, e
                best_params = net_s.get_params()
            if e % 50 == 0:
                print(f" Epoca {e:4d} | train ppl: {perplexity_fast(net_s, X_tr, y_tr):.2f}"
                      f" | val ppl: {val:.2f}")
        # early stopping: si salvano i pesi del momento migliore sulla validazione
        net_s.set_params(best_params)
        print(f" Miglior val ppl: {best_val:.2f} (epoca {best_epoca}) — salvati i pesi di quel punto")
        net_s.save(path)
        print(f"  (pesi salvati in {path})")
    print(f"Tempo: {time.perf_counter() - t0:.1f}s")

    print("\nSimilarità tra parole:")
    print(" gatto-cane :", round(similarity(net_s, corpus, "gatto", "cane"), 3))
    print(" gatto-il :", round(similarity(net_s, corpus, "gatto", "il"), 3))

    def closer(w, k=5):
        sims = [(similarity(net_s, corpus, w, o), o) for o in corpus.words if o != w]
        return sorted(sims, reverse=True)[:k]

    word = "cane"
    print(f"\nParole più vicine a {word}")
    print(closer(word))

    print("\nFrasi generate:")
    for _ in range(10):
        print(" -", generate(net_s, corpus))

    print("\nFrasi che partono da una parola:")
    print(" -", generate(net_s, corpus, "il"))
    print(" -", generate(net_s, corpus, "il gatto"))
    print(" -", generate(net_s, corpus, "il cane"))


def frasi_manuale():
    """Versione a mano (oggetti Neuron, esempio singolo): tenuta per confronto."""
    print_separator("GENERAZIONE FRASI (versione a mano)")
    corpus = load_corpus()
    net_s = load_or_train_sentences_net(
        corpus, emb_dim=EMB_DIM, hidden=HIDDEN, epochs=epoche_frasi,
        lr=lr_frasi_manuale, path=model_path("network_frasi.json"),
    )
    print(f" train ppl: {perplexity(net_s, corpus.train):.2f}"
          f" | val ppl: {perplexity(net_s, corpus.val)}")
    return net_s, corpus


def confronto(epoche=20):
    """Stesso numero di epoche per le due implementazioni, con tempi misurati."""
    print_separator(f"CONFRONTO: versione a mano vs NumPy ({epoche} epoche)")
    corpus = load_corpus()
    X_tr, y_tr = to_xy(corpus.train)
    X_va, y_va = to_xy(corpus.val)

    random.seed(42)
    net_1 = EmbeddingNetwork(len(corpus.words), CONTEXT, EMB_DIM, HIDDEN)
    t0 = time.perf_counter()
    for _ in range(epoche):
        random.shuffle(corpus.train)
        for i, t in corpus.train:
            net_1.train_step_network(i, t, lr_frasi_manuale)
    t_manuale = time.perf_counter() - t0

    net_2 = FastLM(len(corpus.words), CONTEXT, EMB_DIM, HIDDEN, seed=0)
    rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    for _ in range(epoche):
        perm = rng.permutation(len(X_tr))
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            net_2.train_batch(X_tr[b], y_tr[b], lr_frasi)
    t_numpy = time.perf_counter() - t0

    print(f" Manuale: {t_manuale:6.2f}s | val ppl: {perplexity(net_1, corpus.val):.2f}")
    print(f" NumPy  : {t_numpy:6.2f}s | val ppl: {perplexity_fast(net_2, X_va, y_va):.2f}")
    if t_numpy > 0:
        print(f" Speedup: {t_manuale / t_numpy:.0f}x "
              f"(stime complete: manuale {t_manuale / epoche * epoche_frasi:.0f}s"
              f" vs NumPy {t_numpy / epoche * epoche_frasi:.1f}s su {epoche_frasi} epoche)")


def main():
    random.seed(42)
    porte_logiche(load_logic_ports())
    circuiti()

    if "--manuale" in sys.argv:
        frasi_manuale()
    elif "--confronto" in sys.argv:
        epoche = int(sys.argv[sys.argv.index("--confronto") + 1]) if len(sys.argv) > sys.argv.index("--confronto") + 1 else 20
        confronto(epoche)
    else:
        frasi()


if __name__ == "__main__":
    main()
