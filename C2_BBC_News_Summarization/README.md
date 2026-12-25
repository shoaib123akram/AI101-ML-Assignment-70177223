# Task C2 | Abstractive Summarisation of BBC News Articles

**Shoaib Akram | Roll No. 70177223 | Section C | Fall 2026**  
The University of Lahore | Department of Intelligent Systems  
AI-101 Introduction to Artificial Intelligence | Dr. Muhammad Awais

[Notebook](C2_notebook.ipynb) | [PDF report](report/70177223_C2_Report.pdf) | [Data source](data/README.md) | [AI disclosure](AI_DISCLOSURE_C2.md)

## Problem and split

Generate one English sentence describing a BBC article. The notebook reads official XSum Parquet files, normalizes whitespace, removes missing and duplicate articles and samples 20,000 training, 1,000 validation and 1,000 test rows from their respective partitions with seed 42. See the [full audit](results/split_audit.csv), [ordered IDs](results/selected_dataset_ids.csv) and [statistics](results/dataset_statistics.csv).

## Methods

- Lead-1 uses pySBD to extract the first sentence from the complete article.
- The single-layer GRU encoder and decoder use 64-dimensional embeddings and hidden states, Luong attention, full teacher forcing, a training-only 8,000-entry vocabulary, Adam and gradient clipping. Greedy generation is unconstrained apart from special tokens and length.
- T5-small uses its official tokenizer and summarization prefix. Freeze the encoder and decoder up to the input of the final decoder feed-forward sublayer. Store non-padding teacher-forced states as half-precision tensors outside the submission. Optimize the last feed-forward sublayer and final normalization parameters on all training examples for two epochs with AdamW. Live generation uses the full model with four beams, unit length penalty and a three-piece repeat ban.
- Both networks select the checkpoint with the lowest validation loss. Evaluation uses the same 1,000 references and mean stemmed ROUGE F1 on a 0-100 scale.

## Run locally

Use a fresh Python environment, install a compatible PyTorch build and run from this directory. Set C2_CACHE to an external location with several GB free. The default is ~/.cache/ai101_c2.

```bash
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=36000 C2_notebook.ipynb
```

For Colab, copy the folder to your Drive, mount Drive, switch to the folder, install requirements with %pip and set C2_CACHE to a persistent external directory before running. A GPU runtime is optional. The notebook uses CUDA when available. Checkpoints, cached states, generated batches and the 20 full audit articles stay outside the project. Use the same cache to resume. Always start a new cache if changing data, training settings, source code or model version.

The final audit cell writes cases.json into the cache. For a new generation run compare all 20 outputs with the complete articles. If IDs or text change, create a matching audit and update the report interpretation. Do not reuse an audit on different outputs.

## Files

- [Source modules](src/) cover cleaning, Lead-1, GRU, fine-tuning, metrics and plots.
- [Vocabulary](tokenizers/), [figures](figures/), [results](results/) and [report source](report/source/).
- [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum), [T5-small](https://huggingface.co/google-t5/t5-small) and [ROUGE](https://aclanthology.org/W04-1013/).

## Held-out results and limitations

**Why the opening sentence falls short.** Lead-1 scored 16.84 / 1.60 / 12.29 on ROUGE-1 / 2 / L. In article 35487290 the opening includes a playback warning and a score. The reference singles out Rabin Omar. Copying misses this angle. In training, 83.59% of summary bigrams on average were novel.

**Generation and repetition.** The GRU scored 11.17 / 1.45 / 9.79 despite validation loss falling from 5.72 to 4.87. Teacher forcing supplies correct previous tokens during training. At inference, greedy output feeds errors back. In article 35128149 the GRU loops on `the <unk> of` while T5 captures the immigration cap finding. Splitting angle brackets and words for evaluation inflates the GRU average to 48.96 tokens despite its 40-step limit. Repeated bigram/trigram rates were 99.7%/93.9% for GRU, 4.2%/0.6% for Lead-1 and 3.3%/0% for T5. T5 blocks repeated subword trigrams but can still repeat a verb as in the Gillan story.

**Input truncation.** 531 test articles exceeded 400 T5 pieces. The cutoff removed an average 212.45 pieces across all inputs. The word aircraft in reference 38528654 appeared only in the discarded text. T5 ROUGE-L fell from 14.89 in shorter articles to 14.11 in longer ones. Complexity may explain part of this gap. Compare different limits on identical articles to isolate the effect.

**Factual support.** T5 led with 18.89 / 3.04 / 14.47 and averaged 18.25 tokens. Its validation loss fell from 2.905 to 2.849. In the provisional AI audit, 15 summaries had support, 3 contained unsupported claims (15%) and 2 were uncertain. T5 transferred a ranking to Berdych, generalized a spider description and misattributed popularity to Tinder. Vehicle terminology and a corrupted satellite name need review. A small audit cannot establish a population error rate. Check every case against the source before submission.

**Timing.** Four threads on an Intel i5-1035G1, 15.77 GiB RAM. GRU training took 10.68 minutes. T5 recorded 825.85 elapsed minutes including frozen feature extraction and an overnight interruption. Active training time cannot be recovered. T5 generation took 858.77 seconds.

[Report](report/70177223_C2_Report.pdf) | [Examples](results/summary_examples.csv) | [Audit](results/hallucination_analysis.csv) | [Disclosure](AI_DISCLOSURE_C2.md)

Rebuild the PDF with `python report/source/build_report.py` from this folder. Review the narrative if results change.
