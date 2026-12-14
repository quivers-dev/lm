# Generating a string by revealing masked positions

A masked-token predictor gives a distribution at a gap: for *the child
[MASK] soundly*, it scores *slept* against the alternatives. Such
predictions do not by themselves define a language model. We also need a
distribution over lengths and a procedure that turns a sequence of gaps
into a string. *Mask diffusion* supplies both. We draw a length, start
from that many masks, and reverse a finite chain of masking steps,
revealing positions in a random order while the predictor fills them in.

This module defines the reverse reveal probability in QVR and describes
the Python model [`MaskDiffusionLM`](../qvr_lm/diffusion.py), which pairs
a denoising network with a learned length distribution. The construction
follows the absorbing-state diffusion of
[Austin et al. (2021)](https://doi.org/10.48550/arXiv.2107.03006), who train the reverse chain on
chunks of fixed length. The length distribution here extends it to
strings of different lengths. We give the forward process, its reverse,
the exact string probability, and the variational bound used for
training.

## The forward process and its reverse

Let $m$ be a mask symbol outside $\Sigma$, and let
$\beta_1,\ldots,\beta_T$ be masking rates with $0<\beta_t<1$ for $t<T$ and
$\beta_T=1$. The forward process corrupts a string $x_0=w$ independently
at each position: at step $t$, a token that is still visible is replaced
by $m$ with probability $\beta_t$, and a mask stays a mask. A token thus
*survives* through step $t$ with probability

$$s_t=\prod_{u=1}^{t}(1-\beta_u),\qquad s_0=1,\quad s_T=0,$$

so that $x_T$ is all masks, whatever the string.

The reverse process needs the posterior of the forward chain. Consider a
position that is masked at step $t$. It was either masked already at
step $t-1$, with probability $1-s_{t-1}$, or visible and masked at this
step, with probability $s_{t-1}-s_t$. By Bayes' rule, the probability
that it was still visible one step earlier is the *reveal probability*

$$r_t=q\bigl(x_{t-1}^i=w_i\mid x_t^i=m,\ w\bigr)=\frac{s_{t-1}-s_t}{1-s_t}.$$

A position that is visible at step $t$ was visible at step $t-1$ with
the same token. Since $s_0=1$, $r_1=1$: every position still masked
before the last reverse step is revealed by it. A linear schedule
$s_t=1-t/T$ gives $r_t=1/t$
([Austin et al., 2021, Appendix A](https://doi.org/10.48550/arXiv.2107.03006)).

The function {qvr:ref}`reveal` computes $r_t$ from $s_{t-1}$ and $s_t$.
It returns `D.None` unless $0\leq s_t\leq s_{t-1}\leq 1$ and $s_t<1$, the
conditions under which the posterior is defined.

```qvr
import std.data as D

export define reveal(previous : Real, current : Real) : D.Option[Real] !{} =
    if current < 0.0 || current >= 1.0 || previous < current || previous > 1.0 then
        return D.None
    else
        return D.Some((previous - current) / (1.0 - current))

test "reverse reveal probabilities condition on a currently masked position" =
    expect reveal(1.0, 0.75) == D.Some(1.0)
    expect reveal(0.75, 0.5) == D.Some(0.5)
    expect reveal(0.25, 0.0) == D.Some(0.25)
    expect reveal(1.0, 1.0) == D.None
```

## The model

The generative model replaces the unknown token in the posterior with a
prediction. Its parameters are a length distribution
$\lambda=\mathrm{softmax}(\ell)$ on $\{0,\ldots,L\}$ and a network
$f_\theta$ that maps a partially masked string $x_t$ and a step $t$ to
one distribution $\mu_\theta^i(\cdot\mid x_t,t)$ over $\Sigma$ per
position. A string is generated as follows:

1. Draw a length $n\sim\lambda$ and set $x_T=m^n$.
2. For $t=T,\ldots,1$, independently for each masked position $i$, reveal
   it with probability $r_t$, drawing its token from
   $\mu_\theta^i(\cdot\mid x_t,t)$, and otherwise leave it masked. Visible
   positions keep their tokens.

The tokens revealed at one step are drawn independently given $x_t$, and
the network can condition on every position that is already visible. The
maximum length is finite and $r_1=1$, so generation always ends with a
complete string and the model is tight.

A *reveal history* of a string $w$ of length $n$ assigns to each position
the step at which it becomes visible. The string probability sums over
all $T^n$ histories:

$$p_\theta(w)=\lambda_n\sum_{\tau\in\{1,\ldots,T\}^n}\ \prod_{t=1}^{T}\Bigl[(1-r_t)^{|\{i:\tau_i<t\}|}\prod_{i:\tau_i=t}r_t\,\mu_\theta^i(w_i\mid x_t^{\tau},t)\Bigr],$$

where $x_t^\tau$ shows $w_i$ at the positions with $\tau_i>t$ and masks
elsewhere. Histories that agree on the set of visible positions at step
$t$ share the rest of the computation, and `log_mass` exploits this by a
forward recursion over visible sets in log space. The recursion visits at
most $T\,3^n$ transitions between sets, which is exponential in the
length, and `exact_budget` bounds this number, above which `log_mass`
raises an error instead of running.

## Training by a variational bound

For longer strings we maximize a lower bound on $\log p_\theta(w)$. The
forward posterior and the model's reverse step differ only in the token
drawn at a revealed position, so their
[Kullback–Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)
at a masked position is $-r_t\log\mu_\theta^i(w_i\mid x_t,t)$, and the
negative evidence lower bound is

$$-\log p_\theta(w)\ \leq\ -\log\lambda_n+\sum_{t=1}^{T}\mathbb{E}_{x_t\sim q(\cdot\mid w)}\Bigl[-r_t\sum_{i:\,x_t^i=m}\log\mu_\theta^i(w_i\mid x_t,t)\Bigr].$$

The method `variational_loss` forms a one-sample estimate of the right
side for each string. It draws $t$ uniformly from $\{1,\ldots,T\}$, masks
each position independently with probability $1-s_t$, and multiplies the
summed negative log probability of the original tokens at the masked
positions by $T\,r_t$. The estimate is unbiased for the bound. An empty
string contributes only its length term. When $T=1$ every position is
masked and $r_1=1$, the bound holds with equality, and the criterion is
the exact negative log probability.

```python
import torch
from qvr_lm.diffusion import MaskDiffusionLM

class Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.symbol = torch.nn.Embedding(3, 8)
        self.readout = torch.nn.Linear(8, 2)

    def forward(self, tokens, t):
        embeddings = self.symbol(tokens)
        return self.readout(embeddings + embeddings.mean(0))

model = MaskDiffusionLM(Denoiser(), vocabulary=2, max_length=8, betas=[0.5, 1.0])
model.fit([[(), (0, 1), (1, 0)]] * 3, learning_rate=0.01)
sample = model.sample(generator=torch.Generator().manual_seed(3))
```

The [diffusion checks](../checks/test_diffusion.py) enumerate short
strings, confirm that their probabilities sum to one, and compare the
exact score with the training criterion for a one-step schedule. Since
the model exposes `log_mass` and `sample`, the
[whole-string estimators](distribution.qvr.md#fitting-a-user-defined-distribution)
can also fit short strings by exact likelihood or use their scores for
preference learning. The [checkpoint module](checkpoint.qvr.md) discusses
why the conditionals of a masked-token predictor do not determine a
string probability without a construction of this kind.

## References

- Austin, J., Johnson, D. D., Ho, J., Tarlow, D., & van den Berg, R. (2021). Structured denoising diffusion models in discrete state-spaces. In *Advances in Neural Information Processing Systems 34*. [doi:10.48550/arXiv.2107.03006](https://doi.org/10.48550/arXiv.2107.03006)
