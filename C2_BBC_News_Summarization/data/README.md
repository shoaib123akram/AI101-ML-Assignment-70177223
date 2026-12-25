# XSum data and pretrained files

Use [EdinburghNLP/xsum](https://huggingface.co/datasets/EdinburghNLP/xsum/tree/main/data), the BBC extreme summarisation corpus introduced by Narayan, Cohen and Lapata (2018). The dataset card lists the licence as unknown. Check the underlying rights before redistribution. The [T5-small card](https://huggingface.co/google-t5/t5-small) lists Apache-2.0.

The notebook downloads public files from Hugging Face with huggingface_hub and Transformers when absent. For offline execution put the official train-00000-of-00001.parquet, validation-00000-of-00001.parquet and test-00000-of-00001.parquet in an external C2_CACHE folder. Place T5-small config.json, generation_config.json, model.safetensors, spiece.model, tokenizer.json and tokenizer_config.json in the same folder. Do not upload those files.

Source order matters. Compare article text after whitespace normalization and case folding. Preserve the original case for the model. Keep one representative from the earliest split in train, validation, test order. Drop blanks and use uniform reservoir sampling with a new Random(42) per split. Repeated summaries alone remain eligible. See [selected IDs](../results/selected_dataset_ids.csv) and [audit](../results/split_audit.csv). The notebook retains the full source for evidence checks outside the project.
