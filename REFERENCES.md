# References

## Distributions on strings

When an autoregressive model can generate strings of unbounded length,
the probability of eventually stopping matters. The count and recurrent
models give two conditions under which this probability is one.
[Autoregressive models](lm/autoregressive.qvr.md) ·
[Count models](lm/ngram.qvr.md) · [Recurrent models](lm/recurrent.qvr.md)

- Bengio, Ducharme, and Vincent (2000). A Neural Probabilistic Language Model. [Advances in Neural Information Processing Systems 13](https://papers.nips.cc/paper/2000/hash/728f206c2a01bf572b5940d7d9a8fa4c-Abstract.html).
- Chen and Goodman (1996). An Empirical Study of Smoothing Techniques for Language Modeling. [ACL](https://aclanthology.org/P96-1041/).
- Du et al. (2023). A Measure-Theoretic Characterization of Tight Language Models. [ACL](https://aclanthology.org/2023.acl-long.543/).
- Heafield, Pouzyrevsky, Clark, and Koehn (2013). Scalable Modified Kneser-Ney Language Model Estimation. [ACL](https://aclanthology.org/P13-2121/).
- Mikolov et al. (2010). Recurrent neural network based language model. [Interspeech](https://www.isca-archive.org/interspeech_2010/mikolov10_interspeech.html).

A model can also assign probability to a string by marginalizing over a
latent variable, reversing a corruption process, or normalizing scores
over complete strings. [Latent-class strings](lm/strings.qvr.md) ·
[Categorical diffusion](lm/diffusion.qvr.md) · [Whole-string scores](lm/distribution.qvr.md)

- Austin et al. (2021). Structured Denoising Diffusion Models in Discrete State-Spaces. [Advances in Neural Information Processing Systems 34](https://papers.neurips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html) and [supplement](https://papers.neurips.cc/paper_files/paper/2021/file/958c530554f78bcd8e97125b70e6973d-Supplemental.pdf).
- Gu et al. (2018). Non-Autoregressive Neural Machine Translation. [ICLR](https://arxiv.org/abs/1711.02281).
- Rosenfeld (1997). A Whole Sentence Maximum Entropy Language Model. [IEEE Workshop on Automatic Speech Recognition and Understanding](https://www.cs.cmu.edu/~roni/papers/wsme-intro-IEEE-ASRU-9712.pdf).

## Hidden structure and estimation

State paths and parse trees can be summed out exactly in the models
below. When this sum is intractable, the choice of training objective
depends in part on whether the model can score a joint assignment or
only compute an unnormalized score. [Hidden states and grammars](lm/structured.qvr.md) ·
[Importance weighting and noise-contrastive estimation](lm/estimation.qvr.md)

- Brants (2000). TnT – A Statistical Part-of-Speech Tagger. [Sixth Applied Natural Language Processing Conference](https://aclanthology.org/A00-1031/).
- Burda, Grosse, and Salakhutdinov (2016). Importance Weighted Autoencoders. [ICLR](https://arxiv.org/abs/1509.00519).
- Chi and Geman (1998). Estimation of Probabilistic Context-Free Grammars. [Computational Linguistics 24(2)](https://aclanthology.org/J98-2005/).
- Eisner (2016). Inside-Outside and Forward-Backward Algorithms Are Just Backprop (tutorial paper). [Workshop on Structured Prediction for NLP](https://aclanthology.org/W16-5901/).
- Gutmann and Hyvärinen (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models. [AISTATS](https://proceedings.mlr.press/v9/gutmann10a.html).

## Checkpoints and token prediction

The tokenizer determines how a string is represented. The training
objective determines which tokens the model predicts and what context
it receives for each prediction. Low-rank adaptation changes which
parameters are fitted under that objective. [Checkpoint queries](lm/checkpoint.qvr.md) ·
[Pretraining and adaptation examples](lm/examples/pretraining.qvr.md)

- Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. [NAACL-HLT](https://aclanthology.org/N19-1423/).
- Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [arXiv:2106.09685v2](https://arxiv.org/abs/2106.09685v2).
- Kudo and Richardson (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. [EMNLP System Demonstrations](https://aclanthology.org/D18-2012/).
- Sutskever, Vinyals, and Le (2014). Sequence to Sequence Learning with Neural Networks. [Advances in Neural Information Processing Systems 27](https://papers.nips.cc/paper_files/paper/2014/hash/5a18e133cbf9f257297f410bb7eca942-Abstract.html).
- Torroba Hennigen and Kim (2023). Deriving Language Models from Masked Language Models. [ACL](https://aclanthology.org/2023.acl-short.99/).

## Preferences, rewards, and distillation

A preference over two responses, a reward for a sampled response, and a
teacher's distribution over the vocabulary provide different observations
about the same prompt. The worked examples show how each observation
enters the loss. [Post-training objectives](lm/objectives.qvr.md) ·
[Feedback and distillation examples](lm/examples/feedback.qvr.md)

- Ahmadian et al. (2024). Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs. [ACL](https://aclanthology.org/2024.acl-long.662/).
- Ethayarajh et al. (2024). Model Alignment as Prospect Theoretic Optimization. The objectives module cites §4.1 of the revised preprint. [ICML](https://proceedings.mlr.press/v235/ethayarajh24a.html) and [KTO: Model Alignment as Prospect Theoretic Optimization, arXiv:2402.01306v5 (2026)](https://arxiv.org/abs/2402.01306v5).
- Gheshlaghi Azar et al. (2024). A General Theoretical Paradigm to Understand Learning from Human Preferences. [AISTATS](https://proceedings.mlr.press/v238/gheshlaghi-azar24a.html).
- Hinton, Vinyals, and Dean (2015). Distilling the Knowledge in a Neural Network. [arXiv:1503.02531v1](https://arxiv.org/abs/1503.02531).
- Kim and Rush (2016). Sequence-Level Knowledge Distillation. [EMNLP](https://aclanthology.org/D16-1139/).
- Rafailov et al. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. [Advances in Neural Information Processing Systems 36](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html).
- Schulman et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR. [arXiv:1506.02438v6 (2018)](https://arxiv.org/abs/1506.02438v6).
- Schulman et al. (2017). Proximal Policy Optimization Algorithms. [arXiv:1707.06347v2](https://arxiv.org/abs/1707.06347v2).
- Shao et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. [arXiv:2402.03300v3](https://arxiv.org/abs/2402.03300v3).
