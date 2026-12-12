# Predicting a token from a recurrent state

In *the keys to the cabinet*, both *keys* and *cabinet* may bear on the
probability of *are*. A recurrent language model processes the prefix one
token at a time. At the final position, the probability it assigns to
*are* depends on what the state still encodes about *keys* after the
intervening *to the cabinet*. In the [n-gram model](ngram.qvr.md), prefixes ending
in the same $n-1$ tokens receive the same next-token distribution. The
[pretraining examples](examples/pretraining.qvr.md) give the corresponding
alignment of a prefix with its successor.

Learning a vector for each word allows observations of one word to affect
predictions after another. Bengio, Ducharme, and Vincent learn these vectors
jointly with a predictor that sees a fixed window of words. Mikolov and
colleagues instead pass the preceding hidden state back to a sigmoid unit
at each step. The recurrence below uses the latter dependence on the prefix
with a hyperbolic tangent activation. [Bengio et al. (2000, §2)](https://papers.nips.cc/paper/2000/hash/728f206c2a01bf572b5940d7d9a8fa4c-Abstract.html)
and [Mikolov et al. (2010, §2)](https://www.isca-archive.org/interspeech_2010/mikolov10_interspeech.html)

Let $E_i$ be the embedding of token $i$ and $h_0$ the initial state. After
reading token $x_t$, the model updates the state to
$h_t = \tanh(E_{x_t} + h_{t-1} W + b)$. Multiplying this state by the
readout matrix $U$ and adding the vocabulary bias $c$ gives one logit
per possible next token. The same $E$, $W$, and $U$ apply at every position.

```qvr
object Run : Real 1

program recurrent[time : Nat, vocab : Nat, hidden : Nat](
    tokens : Int[Fin time],
    embedding : Real[Fin vocab, Fin hidden],
    transition : Real[Fin hidden, Fin hidden],
    bias : Real[Fin hidden],
    start : Real[Fin hidden],
    readout : Real[Fin hidden, Fin vocab],
    offset : Real[Fin vocab],
) : Run -> Real vocab
    let state = fold(tokens, start, previous -> i -> tanh(embedding[i] + matmul(previous, transition) + bias))
    let logits = matmul(state, readout) + offset
    observe target <- Categorical(logits=logits)
    return logits

export recurrent
```

The `time` argument counts tokens in the prefix. The observation
`target` is the token at the following position. Thus a prefix ending in
*cabinet* and one ending in *keys* are distinct training examples, even
when their targets happen to coincide. To score the first word of a
sentence, include a beginning-of-sentence token as its prefix.

To obtain a distribution on complete strings, reserve an output ID for the
end of the sentence and stop at its first occurrence. With finite weights,
each coordinate of the state stays between $-1$ and $1$, so the logits
remain bounded independently of prefix length. The softmax thus assigns
the end token a positive lower bound after every prefix. If that bound is
$\epsilon$, the probability of continuing for at least $n$ tokens is at
most $(1-\epsilon)^n$, which tends to zero. [Du et al. (2023, §5.3)](https://aclanthology.org/2023.acl-long.543/)

With one hidden unit we can isolate the effect of token order. Give tokens
0 and 1 embeddings 0 and 1, respectively, and let the transition weight
be one. Reading 1 last gives a state of $\tanh(1)$, while reading 0 last
applies $\tanh$ once more to the state reached on reading 1.

```qvr example [numbers=float64]
let a = recurrent(run=[0.0], tokens=[0, 1], embedding=[[0.0], [1.0]], transition=[[1.0]], bias=[0.0], start=[0.0], readout=[[1.0, -1.0]], offset=[0.0, 0.0], target=0)
let b = recurrent(run=[0.0], tokens=[1, 0], embedding=[[0.0], [1.0]], transition=[[1.0]], bias=[0.0], start=[0.0], readout=[[1.0, -1.0]], offset=[0.0, 0.0], target=0)
expect a == [0.761594156, -0.761594156] within 1e-8
expect b == [0.642014992, -0.642014992] within 1e-8
```

## Fitting the readout and the recurrence

The Python interface initializes the weights once and shares them across
prefix lengths. Each row in a batch is an independent prefix of the same
length. To fit prefixes of different lengths, group them by length and
pass the same optimizer to each call to `fit_batch`. This keeps changes
to the token embeddings and the optimizer's running moments across batches.

```python
import torch
from qvr_lm.recurrent import RecurrentLM

model = RecurrentLM(vocab_size=5, hidden_size=8)
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
prefixes = torch.tensor([[0, 1], [0, 2]])
targets = torch.tensor([3, 4])
losses = model.fit_batch(prefixes, targets, optimizer, steps=8)

with torch.no_grad():
    probabilities = model(prefixes).softmax(-1)
```

The Quivers trainer minimizes the summed negative log likelihood of the
observed targets. For instance, if two rows receive probability one half
each, the loss is $2\log 2$ nats. To condition on a state computed outside
this model, bind `start` when calling the QVR program. The Python interface
starts each prefix at zero.

From the package directory, run `python -m pytest -q checks/test_recurrent.py`
to compare the probabilities and parameter updates with a recurrence
evaluated one token at a time.
