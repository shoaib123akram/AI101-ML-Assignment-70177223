# OPUS-100 en-ur

Use [Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100/tree/main/en-ur), configuration en-ur. The notebook reads each official translation struct using PyArrow. It downloads the three Parquet files via huggingface_hub if they are absent from C1_CACHE. The default folder is ~/.cache/ai101_c1. Do not place the cache inside the upload directory.

For offline runs put train-00000-of-00001.parquet, validation-00000-of-00001.parquet and test-00000-of-00001.parquet in that cache. To use frozen MarianMT offline put the [official files](https://huggingface.co/Helsinki-NLP/opus-mt-en-ur/tree/main) there too, including config.json, generation_config.json, source.spm, target.spm, tokenizer_config.json, vocab.json and pytorch_model.bin. Model weights must stay outside the submission.

The dataset card lists the licence as unknown. Consult the underlying OPUS sources for reuse rights. The MarianMT card lists Apache-2.0. A shared OPUS origin makes overlap possible, but the extent is unverified.

Training pairs are NFC normalized and filtered before uniform sampling. The [cleaning table](../results/cleaning_statistics.csv) records every step. Validation and test retain all official rows in order, including long and noisy examples. Only NFC and whitespace are normalized on held-out text. Exact pair exclusion does not rule out similar phrases.
