# Estimating a marginal probability

When a string can arise from several analyses, a joint model can assign
probability to each analysis even when summing over them all would be
expensive. Let $q(z\mid w)$ be a proposal distribution from which we can
sample. Dividing the joint probability $p(w,z)$ by the proposal probability
corrects for how often the proposal selects each analysis. The proposal must
assign positive probability wherever the joint assigns positive mass.

The log of the mean importance weight is one estimate of the log marginal.
Its expectation over independent draws gives a lower bound on the log
marginal. For a particular set of proposal draws, the estimate can exceed the true log marginal. To retain a
zero-weight draw in the denominator, we count it along with the finite log
weights. [Burda, Grosse, and Salakhutdinov (2016, §3 and Appendix A)](https://arxiv.org/abs/1509.00519)

```qvr
import std.data as D
import lm.distribution as M

export define log_mean_weight(weights : D.List[D.Option[Real]]) : D.Option[Real] !{} =
    accumulate(weights, 0, D.None)
where
    define accumulate(xs : D.List[D.Option[Real]], count : Int, total : D.Option[Real]) : D.Option[Real] !{} =
        case xs
            D.Nil =>
                case total
                    D.None =>
                        return D.None
                    D.Some(value) =>
                        return D.Some(value - log(real(count)))
            D.Cons(first, rest) =>
                let sum <- M.log_add(total, first)
                accumulate(rest, count + 1, sum)
```

For instance, suppose each of two equiprobable analyses is drawn once and
their joint probabilities with the observed string are 0.2 and 0.1.
The mean of their corrected weights recovers the marginal 0.3 in this
particular sample. The Python function `importance_estimate` also returns
the normalized weights and their effective sample size.
`fit_latent(model, batches, propose, draws=k)` fits a differentiable
`model.log_joint(word, z)` using a fixed proposal. A trainable continuous
proposal can use reparameterized draws and pass the resulting estimate to
the [custom objective trainer](objectives.qvr.md).

```qvr
define two_analyses() : Real !{} =
    let result <- log_mean_weight(D.Cons(D.Some(log(0.4)), D.Cons(D.Some(log(0.2)), D.Nil)))
    case result
        D.None =>
            return -1.0
        D.Some(value) =>
            return exp(value)

define zero() : D.Option[Real] !{} =
    log_mean_weight(D.Cons(D.None, D.Nil))

test "importance weights correct unequal joint probabilities" [numbers=float64] =
    expect two_analyses() == 0.3 within 1e-10
    expect zero() == D.None
```

## Estimating a global normalizer

For a whole-string model with a tractable noise distribution, we can also fit
the log weights and a log normalizer by discriminating observed strings from
noise samples. With equal numbers of observations and noise samples, the
classifier compares the estimated model log probability with the noise log
probability. [Gutmann and Hyvärinen (2010, §2)](https://proceedings.mlr.press/v9/gutmann10a.html)

For $k$ noise samples per observation, Bayes’ rule adds the log prior odds
of the two classes. Thus the classifier log odds
are the model log weight minus the estimated log normalizer, the noise log
probability, and $\log k$. The negative log likelihood of the binary labels
fits both sets of parameters. The fitted normalizer is an estimate at a
finite sample size.

`NoiseContrastiveModel(log_weight).fit(batches, noise_model)` uses these
odds with fresh draws per update. The noise model implements the
[same score and sample operations](distribution.qvr.md) as a finite lexicon
or a [hidden-state model](structured.qvr.md). The [numerical comparisons](../checks/test_distributions.py)
include a noise distribution for which the exact class odds are known.
