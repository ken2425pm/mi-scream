# MMLU

The MMLU test set (Massive Multitask Language Understanding), used by `tests/` as the knowledge benchmark.

- **Source:** [hendrycks/test](https://github.com/hendrycks/test), the test files; mirrored as the Hugging Face
  dataset [cais/mmlu](https://huggingface.co/datasets/cais/mmlu).
- **Paper:** Hendrycks et al., "Measuring Massive Multitask Language Understanding", ICLR 2021, arXiv:2009.03300.
- **License:** MIT, Copyright (c) 2020 Dan Hendrycks ([LICENSE](LICENSE)).
- **What we use:** `tests/mmlu_test.parquet` (the raw test split) and `tests/mmlu_500.json` (500 items, balanced
  across the 57 subjects, built by `tests/build_subsets.py`). Redistributed here under the MIT license above.

Citation:

```
@article{hendryckstest2021,
  title={Measuring Massive Multitask Language Understanding},
  author={Dan Hendrycks and Collin Burns and Steven Basart and Andy Zou and Mantas Mazeika and Dawn Song
          and Jacob Steinhardt},
  journal={Proceedings of the International Conference on Learning Representations (ICLR)},
  year={2021}
}
```
