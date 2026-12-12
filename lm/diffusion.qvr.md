# Generating a string by revealing masked positions

A masked predictor gives a distribution at a gap. To use its predictions
to define a language model we also need a distribution over lengths and a
procedure for revealing the words. Here we draw the length from a categorical
distribution on $0,\ldots,L$, start with that many masks, and reverse a
finite chain of masking steps. Austin et al. train the reverse chain on chunks of fixed length. The
length distribution here extends that construction to strings of different
lengths. For each length the string probability sums over the orders in
which positions might have been revealed.
[Austin et al. (2021, §§2–4)](https://papers.neurips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html)

Suppose a token survives masking with probability $s_{t-1}$ through step
$t-1$ and with probability $s_t$ through step $t$. Conditional on its being
masked at $t$, the probability of its having been visible one step earlier
is $(s_{t-1}-s_t)/(1-s_t)$. In particular, a linear decrease from one at
time zero to zero at time $T$ gives reveal probability $1/t$. A visible
position keeps its token. [Austin et al. (2021, Supplement §A.3)](https://papers.neurips.cc/paper_files/paper/2021/file/958c530554f78bcd8e97125b70e6973d-Supplemental.pdf)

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

The [Python model](../qvr_lm/diffusion.py) accepts a network mapping
`(noisy_token_ids, t)` to a matrix of clean-token logits, one row per
position. The network can use information from every visible position.
`sample` draws independent reveal decisions and samples tokens at the
selected positions conditional on the current noisy string.
`log_mass` sums all compatible histories in log space for short strings.
The size of this computation grows exponentially with length. Its
`exact_budget` limits the chart calculation.

For longer strings, `fit` samples a time uniformly and applies the forward
corruption to an observed string. At the masked positions, it sums the
negative log probabilities of the original tokens, multiplying by the
reveal probability and the number of times in the schedule. Adding the
negative log probability of the observed length gives one stochastic
estimate of the negative evidence lower bound. An empty string contributes
only its length term.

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

The [diffusion tests](../checks/test_diffusion.py) enumerate short strings,
check their summed mass, and compare the exact score with the training
criterion when the schedule contains one step. The same
[whole-string training operations](distribution.qvr.md) can fit short
strings by exact likelihood or use their scores for preference learning.
