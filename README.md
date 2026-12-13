# Mini_LLM

Reti neurali implementate da zero in Python, con un language model finale in NumPy.
Il progetto è nato come esercizio didattico: prima un neurone, poi una rete a strati,
infine un language model a n-grammi con embedding — prima a mano, poi ottimizzato
con matrici NumPy.

> **English.** Mini_LLM builds neural networks from scratch in Python: a single neuron, a
> feed-forward network with hand-written backpropagation, and finally a small n-gram language
> model with embeddings, first in plain Python and then vectorised with NumPy mini-batches
> (~172× faster). It is meant to be read: every gradient is written out by hand. Run it with
> `pip install numpy` and `python live.py`.

## Installazione

```bash
git clone https://github.com/gabrieleforestieri0912-lab/Mini_LLM.git
cd Mini_LLM
pip install numpy
python live.py
```

## Struttura

| file | contenuto |
|---|---|
| `neuron.py` | `Neuron` singolo, attivazioni (`SIGMOID`, `LINEAR`, `SOFTMAX`) e loss (`MSE`, `CROSS_ENTROPY`) con derivate |
| `network.py` | `Network`: rete feed-forward unica, attivazione (anche per layer) e loss configurabili, backpropagation, salvataggio/caricamento pesi in JSON |
| `sentences.py` | `EmbeddingNetwork` (embedding + softmax, versione a mano), `load_corpus()`/`build_pairs()`, `perplexity`, `similarity`, `generate` |
| `fast.py` | `FastLM`: la stessa rete con matrici NumPy, training mini-batch con early stopping, salvataggio su `.npz` |
| `live.py` | demo completa: porte logiche (AND/OR con un neurone, XOR/XNOR con una rete), circuiti personalizzati, generazione di frasi |
| `data/` | `dataset.json` (porte logiche a 2 e 3 ingressi), `sentences.json` (corpus di ~730 frasi in italiano) e i pesi salvati dei modelli |

## Requisiti

- Python 3.12+
- NumPy (`pip install numpy`)

## Uso

```bash
python live.py                # demo completa (reti a mano per i gate, NumPy per le frasi)
python live.py --manuale      # anche la sezione frasi con la versione a mano
python live.py --confronto    # confronto tempi a mano vs NumPy su 20 epoche
python live.py --confronto 50 # stesso confronto su N epoche
```

Tutti i modelli vengono salvati in `data/` dopo l'addestramento e ricaricati alle
esecuzioni successive, quindi si riaddestra solo la prima volta.

## Cosa si può imparare da questo progetto

- **Backpropagation a mano**: gradiente dell'output (`softmax + cross-entropy` →
  `prob − target`; sigmoide + MSE → `2·(p−t)·p·(1−p)`) e propagazione a ritroso
  attraverso i pesi di connessione.
- **Softmax e cross-entropy**: la derivata della loss si semplifica con quella
  dell'attivazione, il gradiente diventa `prob − one_hot`.
- **Mini-batch**: la loss è la media sul batch (`d_logits /= B`), quindi il
  learning rate adeguato è più alto che nel caso per-esempio; `np.add.at` per
  accumulare i gradienti degli embedding di parole ripetute nel batch.
- **Ordine degli aggiornamenti**: il gradiente rispetto all'input (`dx`) va
  calcolato *prima* di aggiornare `W1`, altrimenti è sbagliato.
- **Early stopping**: col corpus ristretto la val perplexity ha un minimo presto
  e poi risale; si salvano i pesi del punto migliore sulla validazione.
- **Salvataggio/caricamento**: pesi in JSON (`Network`, incluso `EmbeddingNetwork`
  con gli embedding) e `.npz` (`FastLM`).

## Risultati (corpus di 731 frasi, vocabolario 159 parole, 3.651 coppie train / 645 val)

| | versione a mano | NumPy mini-batch |
|---|---|---|
| tempo per 20 epoche | 8,9 s | 0,05 s (**~172×**) |
| early stopping (300 epoche) | — | val ppl 4,5 all'epoca 59 |

I risultati degli sweep rapidi (val ppl migliore): `emb_dim 6` < `12` < `24` (3,84 vs 4,02 vs 4,38,
il dataset è piccolo — modelli più grandi overfittano); `context 3` batte
`context 1` (3,89 vs 4,82); lr 1.0 converge in un quarto delle epoche con la
stessa qualità; batch piccoli (8-16) danno una val ppl leggermente migliore.

Similarità semantica appresa dagli embedding: `gatto–cane` 0,67,
con `cane` vicino a `gatto`, `coniglio`, `cavallo`.

## Licenza

Rilasciato sotto licenza **MIT**. Vedi [LICENSE](LICENSE).
