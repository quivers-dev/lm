# Two sentences with the same first token

A count model's estimates can be checked by hand when the corpus is small
enough, and doing so exposes the conventions that are easy to get wrong:
whether the end of a sentence is a prediction, what an unseen history
predicts, and how much a shorter history contributes. This example fits
the [n-gram estimators](../ngram.qvr.md) to a corpus of two sentences and
derives every tested probability as an exact fraction. We take additive
smoothing first, then updating with a second corpus, then one-count
smoothing.

## Additive smoothing on two sentences

Let *dogs* have ID 0, *bark* ID 1, and *sleep* ID 2, so that $V=3$ and the
end of a sentence has ID 3. The corpus consists of *dogs bark* and *dogs
sleep*. With one pseudocount per outcome, $\alpha=1$, the
[additive estimate](../ngram.qvr.md#additive-smoothing) is
$(c(h,w)+1)/(c(h)+4)$. The history *dogs* occurs twice and is followed
once by each verb, so

$$p(\textit{bark}\mid\textit{dogs})=p(\textit{sleep}\mid\textit{dogs})=\frac{1+1}{2+4}=\frac{1}{3},\qquad p(\mathrm{EOS}\mid\textit{dogs})=\frac{0+1}{2+4}=\frac{1}{6}.$$

At the start of a sentence, *dogs* has probability $(2+1)/(2+4)=1/2$,
and after *bark*, which is followed once by the end, the end has
probability $(1+1)/(1+4)=2/5$.

```qvr
import lm.ngram as N
import std.data as D

define corpus() : D.List[D.List[Int]] !{} =
    return D.Cons(D.Cons(0, D.Cons(1, D.Nil)), D.Cons(D.Cons(0, D.Cons(2, D.Nil)), D.Nil))

define conditional(order : Int, prefix : D.List[Int], token : Int) : D.Option[Real] !{} =
    let data <- corpus()
    let fitted <- N.fit(order, 3, 1.0, data)
    case fitted
        D.None =>
            return D.None
        D.Some(model) =>
            N.probability(model, prefix, token)

test "a bigram counts each successor and includes the sentence boundary" =
    expect conditional(2, D.Cons(0, D.Nil), 1) == D.Some(1/3)
    expect conditional(2, D.Cons(0, D.Nil), 2) == D.Some(1/3)
    expect conditional(2, D.Cons(0, D.Nil), 3) == D.Some(1/6)
    expect conditional(2, D.Cons(0, D.Nil), 0) == D.Some(1/6)
    expect conditional(2, D.Nil, 0) == D.Some(1/2)
    expect conditional(2, D.Cons(1, D.Nil), 3) == D.Some(2/5)
```

The order determines how much of the prefix the estimate can see. A
unigram model pools the six predictions of the corpus, giving *dogs*
probability $(2+1)/(6+4)=3/10$ whatever precedes it. A trigram model
distinguishes *bark* at the start of a sentence, a history absent from
training and thus uniform at $1/4$, from *dogs bark*, which precedes one
end of sentence. A prefix that contains the end-of-sentence ID, or a
token outside the vocabulary, has no probability at all.

```qvr
test "the length of the conditioning history changes the estimate" =
    expect conditional(1, D.Nil, 0) == D.Some(3/10)
    expect conditional(1, D.Cons(2, D.Nil), 3) == D.Some(3/10)
    expect conditional(3, D.Cons(1, D.Nil), 3) == D.Some(1/4)
    expect conditional(3, D.Cons(0, D.Cons(1, D.Nil)), 3) == D.Some(2/5)
    expect conditional(3, D.Cons(2, D.Cons(0, D.Cons(1, D.Nil))), 3) == D.Some(2/5)

test "boundaries cannot appear in the middle of a history" =
    expect conditional(2, D.Cons(3, D.Nil), 1) == D.None
    expect conditional(2, D.Nil, 4) == D.None
    expect conditional(2, D.Nil, -1) == D.None
```

An empty sentence contributes one observation of the end at the start of
a sentence, while an empty corpus provides no evidence about anything.
With a one-word vocabulary and $\alpha=1$, a model fitted to one empty
sentence assigns ending immediately the probability $(1+1)/(1+2)=2/3$,
twice that of the ordinary word, and a model fitted to no sentences
assigns each of the two outcomes $1/2$. The fit is refused for an order
below one, an empty vocabulary, a pseudocount that is not positive, and a
corpus containing a token outside the vocabulary.

```qvr
define empty_probability(data : D.List[D.List[Int]]) : D.Option[Real] !{} =
    let fitted <- N.fit(2, 1, 1.0, data)
    case fitted
        D.None =>
            return D.None
        D.Some(model) =>
            N.probability(model, D.Nil, 1)

test "empty sentences contribute exactly one prediction" =
    expect empty_probability(D.Cons(D.Nil, D.Nil)) == D.Some(2/3)
    expect empty_probability(D.Nil) == D.Some(1/2)

test "invalid settings and tokens yield no fitted model" =
    expect N.fit(0, 1, 1.0, D.Nil) == D.None
    expect N.fit(2, 0, 1.0, D.Nil) == D.None
    expect N.fit(2, 1, 0.0, D.Nil) == D.None
    expect N.fit(2, 1, 1.0, D.Cons(D.Cons(1, D.Nil), D.Nil)) == D.None

define large_pseudocount() : Real !{} =
    let fitted <- N.fit(1, 3, 1e308, D.Nil)
    case fitted
        D.None =>
            return -1.0
        D.Some(model) =>
            let value <- N.probability(model, D.Nil, 3)
            case value
                D.None =>
                    return -1.0
                D.Some(p) =>
                    return p

test "an empty corpus gives every outcome equal mass even at a large pseudocount" [numbers=float64] =
    expect large_pseudocount() == 0.25 within 1e-12
```

To score *dogs bark* under the bigram model we multiply three
conditional probabilities, the last of which is the end:

$$p(\textit{dogs bark})=\frac{1}{2}\cdot\frac{1}{3}\cdot\frac{2}{5}=\frac{1}{15}.$$

The empty sentence has probability $(0+1)/(2+4)=1/6$.

```qvr
define sentence_mass(tokens : D.List[Int]) : Real !{} =
    let data <- corpus()
    let fitted <- N.fit(2, 3, 1.0, data)
    case fitted
        D.None =>
            return -1.0
        D.Some(model) =>
            let value <- N.log_probability(model, tokens)
            case value
                D.None =>
                    return -1.0
                D.Some(score) =>
                    return exp(score)

test "the sequence score includes its final stop" [numbers=float64] =
    expect sentence_mass(D.Cons(0, D.Cons(1, D.Nil))) == 1/15 within 1e-12
    expect sentence_mass(D.Nil) == 1/6 within 1e-12
    expect sentence_mass(D.Cons(9, D.Nil)) == -1.0 within 1e-12
```

## Adding a second corpus

Counts add across corpora. If each sentence is its own batch, estimating
the model on the first batch and updating it on the second should recover
the counts of the pooled corpus, and so the same estimates.

```qvr
define probability_in_batches(prefix : D.List[Int], token : Int) : D.Option[Real] !{} =
    let first = D.Cons(0, D.Cons(1, D.Nil))
    let second = D.Cons(0, D.Cons(2, D.Nil))
    let initial <- N.fit(2, 3, 0.5, D.Cons(first, D.Nil))
    case initial
        D.None =>
            return D.None
        D.Some(model) =>
            let both <- N.update(model, D.Cons(second, D.Nil))
            case both
                D.None =>
                    return D.None
                D.Some(result) =>
                    N.probability(result, prefix, token)

test "a second batch retains the frequencies from both corpora" =
    expect probability_in_batches(D.Cons(0, D.Nil), 1) == D.Some(3/8)
    expect probability_in_batches(D.Cons(0, D.Nil), 2) == D.Some(3/8)
    expect probability_in_batches(D.Nil, 0) == D.Some(5/8)
```

## How much weight does a shorter history receive?

Under [one-count smoothing](../ngram.qvr.md#interpolating-successively-shorter-histories)
with $\beta=\gamma=1$, a history $h$ is interpolated with the next
shorter one with pseudo-weight $a_h=n_1(h)+1$, where $n_1(h)$ counts the
continuations seen exactly once after $h$.

Among the six predictions of the corpus, *bark* and *sleep* each occur
once, while *dogs* and the end occur twice, so $n_1(\varepsilon)=2$ and
$a_\varepsilon=3$. The unigram estimate distributes these three
pseudocounts uniformly among the four outcomes:

$$p_1(\textit{bark})=\frac{1+3\cdot\tfrac{1}{4}}{6+3}=\frac{7}{36}.$$

After *dogs*, both verbs are singletons, so $a_{\textit{dogs}}=3$ again,
and the bigram estimate interpolates with the unigram one:

$$p_1(\textit{bark}\mid\textit{dogs})=\frac{1+3\cdot\tfrac{7}{36}}{2+3}=\frac{19}{60}.$$

A trigram history that was never observed inherits this bigram estimate
unchanged.

```qvr
define one_count(order : Int, prefix : D.List[Int], token : Int) : Real !{} =
    let data <- corpus()
    let fitted <- N.fit_one_count(order, 3, 1.0, 1.0, data)
    case fitted
        D.None =>
            return -1.0
        D.Some(model) =>
            let score <- N.one_count_probability(model, prefix, token)
            case score
                D.None =>
                    return -1.0
                D.Some(p) =>
                    return p

test "one-count smoothing combines observed counts with the shorter history" [numbers=float64] =
    expect one_count(1, D.Nil, 1) == 7/36 within 1e-12
    expect one_count(2, D.Nil, 0) == 83/108 within 1e-12
    expect one_count(2, D.Cons(0, D.Nil), 1) == 19/60 within 1e-12
    expect one_count(2, D.Cons(0, D.Nil), 2) == 19/60 within 1e-12
    expect one_count(2, D.Cons(0, D.Nil), 0) == 11/60 within 1e-12
    expect one_count(2, D.Cons(0, D.Nil), 3) == 11/60 within 1e-12
    expect one_count(2, D.Cons(1, D.Nil), 3) == 29/54 within 1e-12

test "an unseen trigram history inherits the bigram distribution" [numbers=float64] =
    expect one_count(3, D.Cons(1, D.Cons(0, D.Nil)), 1) == 19/60 within 1e-12
    expect one_count(2, D.Cons(3, D.Nil), 1) == -1.0 within 1e-12
    expect one_count(2, D.Nil, 4) == -1.0 within 1e-12
```

The singleton counts are maintained as sentences arrive. The initial
*dogs* occurs twice after the start marker, and its second occurrence
removes it from the singletons of that history, whether the two
sentences are fitted together or in separate batches. The probability of
*dogs bark* is then the product of three interpolated estimates,
$\tfrac{83}{108}\cdot\tfrac{19}{60}\cdot\tfrac{29}{54}$.

```qvr
define updated_sentence(word : D.List[Int]) : Real !{} =
    let first = D.Cons(0, D.Cons(1, D.Nil))
    let second = D.Cons(0, D.Cons(2, D.Nil))
    let initial <- N.fit_one_count(2, 3, 1.0, 1.0, D.Cons(first, D.Nil))
    case initial
        D.None =>
            return -1.0
        D.Some(partial) =>
            let after <- N.update_one_count(partial, D.Cons(second, D.Nil))
            case after
                D.None =>
                    return -1.0
                D.Some(model) =>
                    let value <- N.one_count_log_probability(model, word)
                    case value
                        D.None =>
                            return -1.0
                        D.Some(score) =>
                            return exp(score)

test "online singleton counts and the final stop enter the string probability" [numbers=float64] =
    expect updated_sentence(D.Cons(0, D.Cons(1, D.Nil))) == (83/108) * (19/60) * (29/54) within 1e-12
    expect updated_sentence(D.Nil) == 11/108 within 1e-12
    expect updated_sentence(D.Cons(-1, D.Nil)) == -1.0 within 1e-12
    expect N.fit_one_count(1, 2, 0.0, 1.0, D.Nil) == D.None
    expect N.fit_one_count(1, 2, 1.0, 0.0, D.Nil) == D.None
    expect N.fit_one_count(0, 2, 1.0, 1.0, D.Nil) == D.None
    expect N.fit_one_count(2, 1, 1.0, 1.0, D.Cons(D.Cons(1, D.Nil), D.Nil)) == D.None
```

Every probability above is a ratio of small integers, and the tests
compare against those ratios directly. The
[surprisal example](surprisal.qvr.md) uses the additive estimator on a
larger vocabulary to compare a short history with a long one, and the
[n-gram module](../ngram.qvr.md) describes the Python estimator for
corpora too large to count by hand.
