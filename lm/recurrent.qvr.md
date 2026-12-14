# Predicting a token from a recurrent state

In *the keys to the cabinet*, both *keys* and *cabinet* may bear on the
probability of *are*. An [n-gram model](ngram.qvr.md) of order three
conditions on *the cabinet* alone, and no finite order suffices for every
length of intervening material. A *recurrent language model* instead
reads the prefix one token at a time and carries a fixed-size state from
each position to the next, so that the probability it assigns to *are*
depends on what the state still encodes about *keys* after *to the
cabinet*.

This module defines the simple recurrent network of
[Elman (1990)](https://doi.org/10.1207/s15516709cog1402_1) as a
[QVR program](https://quivers.dev/reference/qvr/probabilistic-programs/)
with a categorical observation at the position after the prefix. We
state the recurrence, show that the resulting model is tight, isolate the
effect of token order with one hidden unit, and then describe the Python
interface that fits the parameters.

## The recurrence

Learning a vector for each word allows observations of one word to affect
predictions after another. [Bengio et al. (2000)](https://papers.nips.cc/paper/2000/hash/728f206c2a01bf572b5940d7d9a8fa4c-Abstract.html) learn these
vectors jointly with a predictor that sees a fixed window of words.
[Mikolov et al. (2010)](https://doi.org/10.21437/Interspeech.2010-343) instead feed the preceding hidden
state back at each step, which removes the window. The program below uses
the latter dependence on the prefix, with a hyperbolic tangent in place
of their sigmoid.

Let $d$ be the hidden size and $V$ the vocabulary size. The parameters
are an embedding matrix $E\in\mathbb{R}^{V\times d}$, a transition matrix
$W\in\mathbb{R}^{d\times d}$, a bias $b\in\mathbb{R}^{d}$, an initial state
$h_0\in\mathbb{R}^{d}$, a readout $U\in\mathbb{R}^{d\times V}$, and an
output bias $c\in\mathbb{R}^{V}$. Vectors are rows. After reading token
$x_t$, the state is

$$h_t=\tanh\bigl(E_{x_t}+h_{t-1}W+b\bigr),$$

and after a prefix of $T$ tokens the next-token distribution is

$$p(x_{T+1}=j\mid x_{\leq T})=\frac{\exp z_j}{\sum_{k=1}^{V}\exp z_k},\qquad z=h_TU+c.$$

The same $E$, $W$, and $U$ apply at every position. The program computes
$h_T$ as a left fold over the token IDs and observes the next token under
a categorical distribution with logits $z$, which it also returns.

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

The static argument `time` counts the tokens of the prefix, and the
observation `target` is the token at the following position. A prefix
ending in *cabinet* and one ending in *keys* are thus distinct training
examples, even when their targets coincide. To score the first word of a
sentence, include a beginning-of-sentence token as its prefix.

## Tightness

To obtain a distribution on complete strings, reserve an output ID for
the end of the sentence and stop at its first occurrence. With finite
weights, every coordinate of $h_t$ lies in $(-1,1)$, so each logit is
bounded independently of the prefix: $|z_j|\leq m$ for
$m=\max_j\bigl(\sum_i|U_{ij}|+|c_j|\bigr)$. The softmax then gives every
output, the end included, probability at least

$$\epsilon=\frac{e^{-m}}{V\,e^{m}}=\frac{e^{-2m}}{V}>0$$

after every prefix. The probability of continuing for at least $n$ tokens
is thus at most $(1-\epsilon)^n$, which tends to zero, and the model is
tight ([Du et al., 2023, §5.3](https://doi.org/10.18653/v1/2023.acl-long.543)). The bound depends on the
boundedness of the activation. A recurrence with an unbounded activation
would need a separate argument.

## The effect of token order

With one hidden unit we can isolate the effect of order. Give tokens 0
and 1 the embeddings 0 and 1, and let $W=1$, $b=0$, and $h_0=0$. Reading
1 last gives the state $\tanh(0\cdot 1+1)=\tanh 1\approx 0.762$, while
reading 0 last applies $\tanh$ once more to the state reached on reading
1, giving $\tanh(\tanh 1)\approx 0.642$. The two prefixes contain the same
tokens, and a model that summed embeddings could not distinguish them.

```qvr example [numbers=float64]
let a = recurrent(run=[0.0], tokens=[0, 1], embedding=[[0.0], [1.0]], transition=[[1.0]], bias=[0.0], start=[0.0], readout=[[1.0, -1.0]], offset=[0.0, 0.0], target=0)
let b = recurrent(run=[0.0], tokens=[1, 0], embedding=[[0.0], [1.0]], transition=[[1.0]], bias=[0.0], start=[0.0], readout=[[1.0, -1.0]], offset=[0.0, 0.0], target=0)
expect a == [0.761594156, -0.761594156] within 1e-8
expect b == [0.642014992, -0.642014992] within 1e-8
```

## Fitting the readout and the recurrence

The Python class `RecurrentLM` in
[`qvr_lm.recurrent`](../qvr_lm/recurrent.py) initializes the parameters
once and shares them across prefix lengths. Each row of a batch is an
independent prefix of the same length. To fit prefixes of different
lengths, group them by length and pass the same optimizer to each call to
`fit_batch`, which keeps the optimizer's running moments across batches.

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

The trainer minimizes the summed negative log likelihood of the observed
targets through Quivers'
[stochastic variational inference](https://quivers.dev/guides/inference-svi/)
loop, with every parameter treated as a point estimate:

$$\mathcal{L}(\theta)=-\sum_{i=1}^{B}\log p_\theta\bigl(y_i\mid x^{(i)}_{\leq T}\bigr).$$

If two rows each receive probability one half, for instance, the loss is
$2\log 2$ nats. To condition on a state computed outside this model, bind
`start` when calling the QVR program. The Python interface starts each
prefix at zero. The [recurrent checks](../checks/test_recurrent.py)
compare the probabilities and parameter updates with a recurrence
evaluated one token at a time.

The [pretraining examples](examples/pretraining.qvr.md) give the
corresponding alignment of a prefix with its successor for checkpoints,
the [likelihood module](likelihood.qvr.md) isolates the categorical
observation used here, and the [surprisal module](surprisal.qvr.md)
applies to the next-token distributions this model defines.

## References

- Bengio, Y., Ducharme, R., & Vincent, P. (2000). A neural probabilistic language model. In *Advances in Neural Information Processing Systems 13*. [papers.nips.cc/paper/2000/hash/728f206c2a01bf572b5940d7d9a8fa4c-Abstract.html](https://papers.nips.cc/paper/2000/hash/728f206c2a01bf572b5940d7d9a8fa4c-Abstract.html)
- Du, L., Torroba Hennigen, L., Pimentel, T., Meister, C., Eisner, J., & Cotterell, R. (2023). A measure-theoretic characterization of tight language models. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 9744–9770. [doi:10.18653/v1/2023.acl-long.543](https://doi.org/10.18653/v1/2023.acl-long.543)
- Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211. [doi:10.1207/s15516709cog1402_1](https://doi.org/10.1207/s15516709cog1402_1)
- Mikolov, T., Karafiát, M., Burget, L., Černocký, J., & Khudanpur, S. (2010). Recurrent neural network based language model. In *Interspeech 2010*, 1045–1048. [doi:10.21437/Interspeech.2010-343](https://doi.org/10.21437/Interspeech.2010-343)
