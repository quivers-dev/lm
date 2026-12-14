# References

Each entry is followed by the modules and examples that cite it.

## Distributions on strings

These works define when a model assigns its mass to finite strings and describe the count, recurrent, whole-string, and diffusion models that do so.

- Austin, J., Johnson, D. D., Ho, J., Tarlow, D., & van den Berg, R. (2021). Structured denoising diffusion models in discrete state-spaces. In *Advances in Neural Information Processing Systems 34*. [doi:10.48550/arXiv.2107.03006](https://doi.org/10.48550/arXiv.2107.03006)
  Cited in [Generating a string by revealing masked positions](lm/diffusion.qvr.md).
- Bengio, Y., Ducharme, R., & Vincent, P. (2000). A neural probabilistic language model. In *Advances in Neural Information Processing Systems 13*. [papers.nips.cc/paper/2000/hash/728f206c2a01bf572b5940d7d9a8fa4c-Abstract.html](https://papers.nips.cc/paper/2000/hash/728f206c2a01bf572b5940d7d9a8fa4c-Abstract.html)
  Cited in [Predicting a token from a recurrent state](lm/recurrent.qvr.md).
- Booth, T. L., & Thompson, R. A. (1973). Applying probability measures to abstract languages. *IEEE Transactions on Computers*, C-22(5), 442–450. [doi:10.1109/T-C.1973.223746](https://doi.org/10.1109/T-C.1973.223746)
  Cited in [Language models in QVR](lm.qvr.md).
- Chen, S. F., & Goodman, J. (1996). An empirical study of smoothing techniques for language modeling. In *Proceedings of the 34th Annual Meeting of the Association for Computational Linguistics*, 310–318. [doi:10.3115/981863.981904](https://doi.org/10.3115/981863.981904)
  Cited in [How much of the preceding sentence does a count model retain?](lm/ngram.qvr.md).
- Chen, S. F., & Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech & Language*, 13(4), 359–393. [doi:10.1006/csla.1999.0128](https://doi.org/10.1006/csla.1999.0128)
  Cited in [How much of the preceding sentence does a count model retain?](lm/ngram.qvr.md).
- Du, L., Torroba Hennigen, L., Pimentel, T., Meister, C., Eisner, J., & Cotterell, R. (2023). A measure-theoretic characterization of tight language models. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 9744–9770. [doi:10.18653/v1/2023.acl-long.543](https://doi.org/10.18653/v1/2023.acl-long.543)
  Cited in [Language models in QVR](lm.qvr.md) · [A next-symbol model with explicit termination](lm/autoregressive.qvr.md) · [How much of the preceding sentence does a count model retain?](lm/ngram.qvr.md) · [Predicting a token from a recurrent state](lm/recurrent.qvr.md).
- Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211. [doi:10.1207/s15516709cog1402_1](https://doi.org/10.1207/s15516709cog1402_1)
  Cited in [Predicting a token from a recurrent state](lm/recurrent.qvr.md).
- Gu, J., Bradbury, J., Xiong, C., Li, V. O. K., & Socher, R. (2018). Non-autoregressive neural machine translation. In *6th International Conference on Learning Representations*. [doi:10.48550/arXiv.1711.02281](https://doi.org/10.48550/arXiv.1711.02281)
  Cited in [Dependence among tokens without predicting them in order](lm/strings.qvr.md).
- Heafield, K., Pouzyrevsky, I., Clark, J. H., & Koehn, P. (2013). Scalable modified Kneser-Ney language model estimation. In *Proceedings of the 51st Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, 690–696. [aclanthology.org/P13-2121](https://aclanthology.org/P13-2121/)
  Cited in [How much of the preceding sentence does a count model retain?](lm/ngram.qvr.md).
- Katz, S. M. (1987). Estimation of probabilities from sparse data for the language model component of a speech recognizer. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 35(3), 400–401. [doi:10.1109/TASSP.1987.1165125](https://doi.org/10.1109/TASSP.1987.1165125)
  Cited in [How much of the preceding sentence does a count model retain?](lm/ngram.qvr.md).
- Mikolov, T., Karafiát, M., Burget, L., Černocký, J., & Khudanpur, S. (2010). Recurrent neural network based language model. In *Interspeech 2010*, 1045–1048. [doi:10.21437/Interspeech.2010-343](https://doi.org/10.21437/Interspeech.2010-343)
  Cited in [Predicting a token from a recurrent state](lm/recurrent.qvr.md).
- Rosenfeld, R. (1997). A whole sentence maximum entropy language model. In *1997 IEEE Workshop on Automatic Speech Recognition and Understanding Proceedings*, 230–237. [doi:10.1109/ASRU.1997.659010](https://doi.org/10.1109/ASRU.1997.659010)
  Cited in [Inference from a string probability](lm/distribution.qvr.md).

## Hidden structure and estimation

State paths and parse trees can be summed out exactly in some models. Where the sum is intractable, these works supply bounds and estimators.

- Brants, T. (2000). TnT: A statistical part-of-speech tagger. In *Proceedings of the Sixth Conference on Applied Natural Language Processing*, 224–231. [doi:10.3115/974147.974178](https://doi.org/10.3115/974147.974178)
  Cited in [Which hidden structures could have produced this string?](lm/structured.qvr.md).
- Burda, Y., Grosse, R., & Salakhutdinov, R. (2016). Importance weighted autoencoders. In *4th International Conference on Learning Representations*. [doi:10.48550/arXiv.1509.00519](https://doi.org/10.48550/arXiv.1509.00519)
  Cited in [Estimating a marginal probability](lm/estimation.qvr.md).
- Chi, Z., & Geman, S. (1998). Estimation of probabilistic context-free grammars. *Computational Linguistics*, 24(2), 299–305. [aclanthology.org/J98-2005](https://aclanthology.org/J98-2005/)
  Cited in [Which hidden structures could have produced this string?](lm/structured.qvr.md).
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B (Methodological)*, 39(1), 1–22. [doi:10.1111/j.2517-6161.1977.tb01600.x](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)
  Cited in [Which hidden structures could have produced this string?](lm/structured.qvr.md).
- Eisner, J. (2016). Inside-outside and forward-backward algorithms are just backprop (tutorial paper). In *Proceedings of the Workshop on Structured Prediction for NLP*, 1–17. [doi:10.18653/v1/W16-5901](https://doi.org/10.18653/v1/W16-5901)
  Cited in [Which hidden structures could have produced this string?](lm/structured.qvr.md).
- Gutmann, M., & Hyvärinen, A. (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models. In *Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics*, PMLR 9, 297–304. [proceedings.mlr.press/v9/gutmann10a.html](https://proceedings.mlr.press/v9/gutmann10a.html)
  Cited in [Estimating a marginal probability](lm/estimation.qvr.md).

## Checkpoints and token prediction

These works introduce the tokenizations, architectures, pretraining objectives, and adapters that the checkpoint interface exposes.

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, 4171–4186. [doi:10.18653/v1/N19-1423](https://doi.org/10.18653/v1/N19-1423)
  Cited in [Which tokens does the model predict?](lm/examples/pretraining.qvr.md).
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. arXiv preprint. [doi:10.48550/arXiv.2106.09685](https://doi.org/10.48550/arXiv.2106.09685)
  Cited in [Updating a checkpoint in QVR](lm/adaptation.qvr.md) · [Which tokens does the model predict?](lm/examples/pretraining.qvr.md).
- Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 66–71. [doi:10.18653/v1/D18-2012](https://doi.org/10.18653/v1/D18-2012)
  Cited in [Querying a checkpoint](lm/checkpoint.qvr.md).
- Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, 21(140), 1–67. [doi:10.48550/arXiv.1910.10683](https://doi.org/10.48550/arXiv.1910.10683)
  Cited in [Which tokens does the model predict?](lm/examples/pretraining.qvr.md).
- Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 1715–1725. [doi:10.18653/v1/P16-1162](https://doi.org/10.18653/v1/P16-1162)
  Cited in [Fit a causal model from a sharded corpus](lm/examples/corpus.qvr.md).
- Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. In *Advances in Neural Information Processing Systems 27*. [doi:10.48550/arXiv.1409.3215](https://doi.org/10.48550/arXiv.1409.3215)
  Cited in [Querying a checkpoint](lm/checkpoint.qvr.md).
- Torroba Hennigen, L., & Kim, Y. (2023). Deriving language models from masked language models. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, 1149–1159. [doi:10.18653/v1/2023.acl-short.99](https://doi.org/10.18653/v1/2023.acl-short.99)
  Cited in [Language models in QVR](lm.qvr.md) · [Querying a checkpoint](lm/checkpoint.qvr.md).

## Preferences, rewards, and distillation

A preference over two responses, a reward for a sampled response, and a teacher's distribution provide different observations about the same prompt.

- Ahmadian, A., Cremer, C., Gallé, M., Fadaee, M., Kreutzer, J., Pietquin, O., Üstün, A., & Hooker, S. (2024). Back to basics: Revisiting REINFORCE-style optimization for learning from human feedback in LLMs. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 12248–12267. [doi:10.18653/v1/2024.acl-long.662](https://doi.org/10.18653/v1/2024.acl-long.662)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324–345. [doi:10.1093/biomet/39.3-4.324](https://doi.org/10.1093/biomet/39.3-4.324)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Ethayarajh, K., Xu, W., Muennighoff, N., Jurafsky, D., & Kiela, D. (2024). KTO: Model alignment as prospect theoretic optimization. In *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235. [doi:10.48550/arXiv.2402.01306](https://doi.org/10.48550/arXiv.2402.01306)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Gheshlaghi Azar, M., Rowland, M., Piot, B., Guo, D., Calandriello, D., Valko, M., & Munos, R. (2024). A general theoretical paradigm to understand learning from human preferences. In *Proceedings of the 27th International Conference on Artificial Intelligence and Statistics*, PMLR 238. [doi:10.48550/arXiv.2310.12036](https://doi.org/10.48550/arXiv.2310.12036)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. arXiv preprint. [doi:10.48550/arXiv.1503.02531](https://doi.org/10.48550/arXiv.1503.02531)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Kim, Y., & Rush, A. M. (2016). Sequence-level knowledge distillation. In *Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing*, 1317–1327. [doi:10.18653/v1/D16-1139](https://doi.org/10.18653/v1/D16-1139)
  Cited in [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Kullback, S., & Leibler, R. A. (1951). On information and sufficiency. *The Annals of Mathematical Statistics*, 22(1), 79–86. [doi:10.1214/aoms/1177729694](https://doi.org/10.1214/aoms/1177729694)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md).
- Plackett, R. L. (1975). The analysis of permutations. *Applied Statistics*, 24(2), 193–202. [doi:10.2307/2346567](https://doi.org/10.2307/2346567)
  Cited in [Inference from a string probability](lm/distribution.qvr.md).
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. In *Advances in Neural Information Processing Systems 36*. [doi:10.48550/arXiv.2305.18290](https://doi.org/10.48550/arXiv.2305.18290)
  Cited in [Inference from a string probability](lm/distribution.qvr.md) · [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. In *4th International Conference on Learning Representations*. [doi:10.48550/arXiv.1506.02438](https://doi.org/10.48550/arXiv.1506.02438)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md).
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint. [doi:10.48550/arXiv.1707.06347](https://doi.org/10.48550/arXiv.1707.06347)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint. [doi:10.48550/arXiv.2402.03300](https://doi.org/10.48550/arXiv.2402.03300)
  Cited in [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696)
  Cited in [Inference from a string probability](lm/distribution.qvr.md) · [What information does a preference provide?](lm/objectives.qvr.md) · [Whose response should the policy prefer?](lm/examples/feedback.qvr.md).

## Surprisal and entropy

These works define the information-theoretic quantities reported along a string and relate them to word-level measures.

- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. In *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
  Cited in [Surprisal and entropy along a string](lm/surprisal.qvr.md).
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
  Cited in [Surprisal and entropy along a string](lm/surprisal.qvr.md).
- Oh, B.-D., & Schuler, W. (2024). Leading whitespaces of language models' subword vocabulary pose a confound for calculating word probabilities. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 3464–3472. [doi:10.18653/v1/2024.emnlp-main.202](https://doi.org/10.18653/v1/2024.emnlp-main.202)
  Cited in [Surprisal and entropy along a string](lm/surprisal.qvr.md).
- Pimentel, T., & Meister, C. (2024). How to compute the probability of a word. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 18358–18375. [doi:10.18653/v1/2024.emnlp-main.1020](https://doi.org/10.18653/v1/2024.emnlp-main.1020)
  Cited in [Surprisal and entropy along a string](lm/surprisal.qvr.md).
- Pimentel, T., Meister, C., Wilcox, E. G., Levy, R. P., & Cotterell, R. (2023). On the effect of anticipation on reading times. *Transactions of the Association for Computational Linguistics*, 11, 1624–1642. [doi:10.1162/tacl_a_00603](https://doi.org/10.1162/tacl_a_00603)
  Cited in [Surprisal and entropy along a string](lm/surprisal.qvr.md).
- Rényi, A. (1961). On measures of entropy and information. In *Proceedings of the Fourth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 547–561. [projecteuclid.org/euclid.bsmsp/1200512181](https://projecteuclid.org/euclid.bsmsp/1200512181)
  Cited in [Surprisal and entropy along a string](lm/surprisal.qvr.md).
- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423. [doi:10.1002/j.1538-7305.1948.tb01338.x](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)
  Cited in [Surprisal and entropy along a string](lm/surprisal.qvr.md).
- Smith, N. J., & Levy, R. (2013). The effect of word predictability on reading time is logarithmic. *Cognition*, 128(3), 302–319. [doi:10.1016/j.cognition.2013.02.013](https://doi.org/10.1016/j.cognition.2013.02.013)
  Cited in [Surprisal and entropy along a string](lm/surprisal.qvr.md).
