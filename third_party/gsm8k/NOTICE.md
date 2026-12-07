# GSM8K

The GSM8K test set (Grade School Math 8K), used by `tests/` as the arithmetic benchmark.

- **Source:** [openai/grade-school-math](https://github.com/openai/grade-school-math) (archived), the `test.jsonl`
  file; mirrored as the Hugging Face dataset [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k).
- **Paper:** Cobbe et al., "Training Verifiers to Solve Math Word Problems", arXiv:2110.14168 (2021).
- **License:** MIT, Copyright (c) 2021 OpenAI ([LICENSE](LICENSE)).
- **What we use:** `tests/gsm8k_test.jsonl` (the raw test file) and `tests/gsm8k_500.json` (the first 500 items,
  question + the final number after `####`, built by `tests/build_subsets.py`). Redistributed here under the MIT
  license above.

Citation:

```
@article{cobbe2021gsm8k,
  title={Training Verifiers to Solve Math Word Problems},
  author={Cobbe, Karl and Kosaraju, Vineet and Bavarian, Mohammad and Chen, Mark and Jun, Heewoo and Kaiser, Lukasz
          and Plappert, Matthias and Tworek, Jerry and Hilton, Jacob and Nakano, Reiichiro and Hesse, Christopher
          and Schulman, John},
  journal={arXiv preprint arXiv:2110.14168},
  year={2021}
}
```
