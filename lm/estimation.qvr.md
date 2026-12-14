# Estimating a marginal probability

When a string can arise from several analyses, a joint model
$p(w,z)$ can score each analysis $z$ even when the sum
$p(w)=\sum_z p(w,z)$ has too many terms to compute. And when a model
assigns each string an unnormalized weight, the sum over strings that
would normalize it is usually out of reach as well. Both problems ask for
a sum over a space that can be sampled but not enumerated.

This module treats the two cases in turn. For a latent analysis, we
estimate the marginal by importance sampling and fit the joint model to a
lower bound on its log. For an unnormalized whole-string model, we fit
the weights and the log normalizer together by noise-contrastive
estimation. The exact counterparts, for spaces small enough to enumerate,
are in the [distribution](distribution.qvr.md) and
[structured](structured.qvr.md) modules.

## Importance weights

Let $q(z\mid w)$ be a *proposal* distribution from which we can sample
and whose probabilities we can evaluate, with $q(z\mid w)>0$ wherever
$p(w,z)>0$. For independent draws $z_1,\ldots,z_K\sim q(\cdot\mid w)$, the
mean of the
[importance weights](https://en.wikipedia.org/wiki/Importance_sampling)

$$\hat p_K(w)=\frac{1}{K}\sum_{k=1}^{K}\frac{p(w,z_k)}{q(z_k\mid w)}$$

is an unbiased estimate of $p(w)$: dividing by the proposal probability
corrects for how often the proposal selects each analysis. Its logarithm
is biased downward, since by Jensen's inequality

$$\mathbb{E}\bigl[\log\hat p_K(w)\bigr]\leq\log\mathbb{E}\bigl[\hat p_K(w)\bigr]=\log p(w),$$

and the bound tightens monotonically as $K$ grows
([Burda et al., 2016](https://doi.org/10.48550/arXiv.1509.00519)). For a particular set of draws the
estimate can still exceed $\log p(w)$. Only its expectation is bounded.

The function {qvr:ref}`log_mean_weight` takes the log weights
$\log p(w,z_k)-\log q(z_k\mid w)$, with `D.None` for a weight of zero,
and returns $\log\hat p_K$ by the stable addition of
[`lm.distribution.log_add`](distribution.qvr.md). A zero weight adds
nothing to the sum but still counts in the denominator $K$, as
unbiasedness requires. The result is `D.None` when every weight is zero
and for an empty list.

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

Suppose, for instance, that each of two equiprobable analyses is drawn
once and that their joint probabilities with the observed string are 0.2
and 0.1. The proposal probability of each is one half, so the weights are
0.4 and 0.2, and their mean recovers the marginal 0.3 exactly in this
sample.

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

In Python, `importance_estimate` in
[`qvr_lm.latent`](../qvr_lm/latent.py) returns the same log mean weight
together with the self-normalized weights
$\tilde\omega_k=\omega_k/\sum_j\omega_j$ and their
[effective sample size](https://en.wikipedia.org/wiki/Effective_sample_size)
$1/\sum_k\tilde\omega_k^2$, which falls from $K$ toward one as the weights
concentrate on a few draws. `fit_latent(model, batches, propose, draws=k)`
fits a differentiable `model.log_joint(word, z)` by ascending the mean
of $\log\hat p_K$ over each batch with a fixed proposal. A trainable
continuous proposal can use reparameterized draws and pass the resulting
estimate to the [scalar trainer](objectives.qvr.md#fitting-a-scalar-criterion).
When the analyses can be listed, `marginal_log_mass` sums them exactly.

## Estimating a global normalizer

A whole-string model assigns a log weight $f_\theta(w)$ with an unknown
normalizer $Z_\theta=\sum_w\exp f_\theta(w)$.
[Noise-contrastive estimation](https://en.wikipedia.org/wiki/Noise-contrastive_estimation)
replaces the sum with a classification problem
([Gutmann and Hyvärinen, 2010](https://proceedings.mlr.press/v9/gutmann10a.html)): we treat the log
normalizer as a free parameter $c$ and train a classifier to tell
observed strings from samples of a known noise distribution $q$.

With $k$ noise samples per observation, the prior odds of *data* against
*noise* are $1/k$, and by Bayes' rule the posterior log odds that a
string $w$ is data, under the model $\exp(f_\theta(w)-c)$, are

$$\ell(w)=f_\theta(w)-c-\log q(w)-\log k.$$

The criterion is the binary cross entropy of the labels, averaged over
all the strings of a batch:

$$\mathcal{L}(\theta,c)=\frac{1}{N+M}\Bigl[\sum_{i=1}^{N}\log\bigl(1+e^{-\ell(w_i)}\bigr)+\sum_{j=1}^{M}\log\bigl(1+e^{\ell(\tilde w_j)}\bigr)\Bigr],$$

for $N$ observations $w_i$ and $M=kN$ noise draws $\tilde w_j$. When the
model family contains the data distribution, the criterion is minimized
in the limit of many samples by a normalized model, so that $c$ converges
to $\log Z_\theta$. At a finite sample size the fitted $c$ is an
estimate, and $\exp(f_\theta(w)-c)$ need not sum to one.

`NoiseContrastiveModel(log_weight).fit(batches, noise_model)` minimizes
this criterion with fresh noise draws at each update. The noise model
implements the same `log_mass` and `sample` methods as any
[string distribution](distribution.qvr.md#fitting-a-user-defined-distribution),
for instance a finite lexicon or a
[hidden Markov model](structured.qvr.md), and it must assign positive
probability to every observation. The
[numerical comparisons](../checks/test_distributions.py) include a noise
distribution for which the exact class odds are known.

The choice between the two estimators follows from what the model can
compute. A joint probability with a tractable proposal supports the
importance-weighted bound, and an unnormalized weight with a tractable
noise distribution supports the contrastive criterion. The
[mask diffusion model](diffusion.qvr.md) is a third case, in which the
latent variable is a reveal history and the bound has a closed form per
step.

## References

- Burda, Y., Grosse, R., & Salakhutdinov, R. (2016). Importance weighted autoencoders. In *4th International Conference on Learning Representations*. [doi:10.48550/arXiv.1509.00519](https://doi.org/10.48550/arXiv.1509.00519)
- Gutmann, M., & Hyvärinen, A. (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models. In *Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics*, PMLR 9, 297–304. [proceedings.mlr.press/v9/gutmann10a.html](https://proceedings.mlr.press/v9/gutmann10a.html)
