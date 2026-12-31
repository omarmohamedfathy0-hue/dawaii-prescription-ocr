# DAWAII · Prescription OCR research

**Can a small adapter improve line transcription while preserving uncertainty?** DAWAII implements an experiment for comparing a frozen Qwen3-VL model and a QLoRA adapter on the same held-out synthetic document images. The evaluation keeps the original predictions, counts missed and extra items, and tracks unreadable lines separately.

This is an experimental document transcription project. The walkthrough uses pictures of stationery lists. Use synthetic documents only. The project has no clinical validation and must never guide treatment or dispensing.

## Current evaluation · December 31, 2026

The evidence covers the scorer, input validation and simulated-response tests. **No verified base-model/adapter performance comparison was completed.** A matching verified base checkpoint, trained adapter and disjoint labeled synthetic document splits are required before reporting VLM transcription performance. No clinical performance is claimed.

## Try the evaluator in under a minute

From the repository root, run the standard-library example with Python 3.10 or newer.

~~~bash
python -m dawaii.core
~~~

The fixture contains two reference lines, `Blue pencil` and `White chalk`. The simulated reader returns `Blue pncil` and `UNREADABLE`. The first line receives a fuzzy match. The second counts as a missed reference and an abstention. The suggested spelling appears separately from the original text.

| Fixture metric | Value |
| --- | ---: |
| Exact matches | 0 |
| Matches at similarity ≥ 0.85 | 1 |
| Missed lines | 1 |
| Extra lines | 0 |
| Abstentions | 1 |

These counts illustrate the scoring rules. Model performance remains unmeasured in this release.

## Run the image walkthrough

Create and activate a virtual environment. The local data tools need only Pillow.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m dawaii.synthetic
python -m dawaii.train --data data/demo --evaluate --check
~~~

The generator creates three printed pages under `data/demo/` and refuses to overwrite an existing directory. The final command checks both splits without downloading model weights. Skip the generation command if the notebook already created the fixture.

Eight tests run with Pillow alone. When PyTorch is available, three additional CPU tests use simulated model responses and real tensors to check prompt masking, answer slicing and malformed output handling. No test downloads a checkpoint.

For an interactive tour, install `requirements-notebook.txt` and run `python -m jupyterlab walkthrough.ipynb`. Run all cells from the repository root. The notebook displays a generated page, compares candidate labels and demonstrates the effect of changing the evaluation threshold.

## How the experiment works

1. **Validate input.** Before model loading, the validator checks that each image stays inside the image folder. It rejects repeated paths within a split and detects identical processed images shared across evaluated splits, even when filenames differ. It accepts single-frame JPEG and PNG images up to 5 MiB and 12 megapixels. It corrects rotation, converts pixels to RGB and resizes to multiples of 32.
2. **Tune the language model.** The training path loads [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) in 4-bit NF4. It trains rank-16 LoRA adapters on the query and value projections. The collator verifies that the prompt tokens exactly prefix the training sequence, then masks those tokens from the loss.
3. **Compare predictions.** The evaluation runs deterministic decoding twice on each test split, first with the adapter disabled and then enabled. It reports aggregate counts. A malformed JSON response increments the invalid-response count and leaves all readable references on that page unmatched.
4. **Review ambiguity.** The scorer normalizes case and whitespace and greedily matches the most similar remaining pair on each page. The similarity function uses Python's SequenceMatcher. Each line counts at most once. Optional catalogue suggestions use a lower 0.65 threshold and never change the text used for scoring.

### Data contract

Place each image under `data/images/`. Both `data/train.json` and `data/test.json` contain arrays of records like this one.

~~~json
[
  {
    "image": "page-001.png",
    "items": [{"raw_text": "Green marker"}, {"item_type": "unreadable"}]
  }
]
~~~

A list of plain strings also works for `items`. Recognized item types are `item`, `drug`, `medication` and `unreadable`. Use disjoint writers, templates and source documents across splits. The pixel comparison can miss similar crops and lossy recompressions. Keep images, labels and adapters outside version control.

### Optional single-GPU experiment

Use a CUDA-capable environment with compatible PyTorch, torchvision and bitsandbytes builds. Check disk space, VRAM and the model terms before the first download. The commands below assume you supplied your own synthetic dataset in `data/`.

~~~bash
python -m pip install -r requirements-training.txt
python -m dawaii.train --data data --evaluate --check
python -m dawaii.train --data data
python -m dawaii.train --data data --full --evaluate
~~~

The default training run performs three optimizer steps and saves no adapter. The full run trains for four epochs with a batch size of one, four gradient accumulation steps and a cosine learning rate schedule starting from a configured peak of 0.0001. It writes the adapter and processor to `artifacts/adapter/`. Use a fresh working copy or preserve any previous adapter before running again.

## Scope and reproducibility

The implementation refactors Omar Mohamed Fathy's DAWAII Kaggle training experiment. The local tests exercise input validation, abstentions, duplicate predictions and human-review candidates. The GPU path requires separate validation on representative data. Greedy matching can choose a suboptimal pairing when several lines look alike. A high string similarity can hide a consequential character change. Review the exact-match and abstention counts together, and never use similarity as a probability of correctness.
