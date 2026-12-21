# C1 | English-to-Urdu Neural Machine Translation

**Shoaib Akram | 70177223 | Section C | Fall 2026**  
The University of Lahore, Department of Intelligent Systems  
AI-101 Introduction to Artificial Intelligence | Dr. Muhammad Awais

[Executed notebook](C1_notebook.ipynb) ? [Report](report/70177223_C1_Report.pdf) ? [AI disclosure](AI_DISCLOSURE_C1.md)

## Data and architecture

Translate English to Urdu with a recurrent network trained from scratch. Of 753,913 training pairs, 431,132 passed filtering. Uniform reservoir sampling selected 50,000 with seed 42. All 2,000 validation and 2,000 test examples were retained. See the [data guide](data/README.md) and [cleaning audit](results/cleaning_statistics.csv).

Training-only SentencePiece BPE uses two 4,000-piece vocabularies. The model uses 64-dimensional embeddings, one 64-unit GRU on each side, masked Luong attention and full teacher forcing. Adam, dropout 0.2, gradient clipping at 1 and validation patience 2 were used. The comparison uses frozen Helsinki-NLP/opus-mt-en-ur with greedy decoding. No fine-tuning.

## Official test results

| System | Pairs | sacreBLEU | chrF | Seconds |
|---|---:|---:|---:|---:|
| Greedy | 2000 | 1.776 | 13.005 | 6.92 |
| Beam4 | 2000 | 1.633 | 12.272 | 18.54 |
| Marian | 2000 | 26.296 | 45.027 | 337.89 |

Training with validation took 374.8 seconds. Epoch 5 of 5 had the lowest validation loss. Local Windows-11-10.0.26300-SP0, Python 3.14.3, PyTorch 2.10.0+cpu, Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz, 15.77 GiB RAM. The CPU build used 4 threads. Detected GPU NVIDIA GeForce MX230, 2048 MiB was idle. Inference timings exclude model loading. Custom input encoding was precomputed. Marian includes tokenization.

**1. How large is the performance gap?** Marian exceeded greedy by 24.52 BLEU and 32.02 chrF. A pretrained Transformer has much broader translation experience than our small GRU trained for five epochs. Shared OPUS sources make overlap possible, but these results cannot establish specific pretraining exposure. In row 1647 Marian reproduced a reference about a painting even though the source is a photo credit. This is a warning about reference quality and possible overlap, not proof of memorization.

**2. Which errors dominate?** Among the three measured markers, adjacent repetition was most common for greedy (546 rows), followed by unknown markers (189) and Latin strings (106). Beam reduced repetition to 401 but produced 581 answers under half the reference length compared with 327 for greedy. The flags overlap, include punctuation and may count names. They cannot rank hallucinations or grammatical errors reliably.

- Row 324 illustrates good reordering. English puts the verb before man. Urdu places the object and its marker before the final verb. The first attention map peaks on man for both the noun and marker. The final verb also attends there, so attention is not a word dictionary.
- Row 1753 substitutes Pharaoh (greedy) or Moses (beam) for Aad. The second heatmap peaks on belied when generating the wrong subject. Row 1386 drops the family in the beam answer. Greedy supplies an awkward object phrase where the family should appear.
- In row 1 the greedy output mixes unknown markers with Latin letters. Marian introduces the name Sangmin and the agreement in the possessive and verb phrase warrants review. Row 1625 degenerates into repeated dashes. Row 1261 even has a Spanish reference. Independent Urdu review is needed.

**3. Length and search.** Both custom decoders peaked at 11-15 English words (2.75 and 2.93 BLEU). Above the 30-word training limit they fell to 1.08 and 0.80. Marian ranged from 22.68 to 31.37 without a steady decline. Beam gained on shorter buckets but lost 0.14 corpus BLEU and 0.73 chrF overall. Corpus BLEU pools n-grams and applies a brevity penalty, so averaging bucket scores is misleading. Beam took 2.68 times as long as greedy. Search cannot repair missing knowledge.

**Conclusion.** Frozen Marian gave the strongest reference overlap. Greedy was the better custom option overall. A larger model and a bilingual audit of long examples and names are useful next steps. Exact matching cannot exclude paraphrases. Both official evaluation splits retain repeated rows and noisy references. The ten examples are selected by overlap, including two different references for the same English source.

## Reproduce

Run from the project directory in a fresh environment. For Colab, upload the folder, change to it, install requirements and set C1_CACHE on persistent storage.

```bash
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 C1_notebook.ipynb
python report/source/build_report.py
```

The default external cache is ~/.cache/ai101_c1. Set C1_CACHE to an empty directory for fresh training. The notebook resumes resume.pt for matching settings and restores best.pt before evaluation. Change the cache when changing the corpus or architecture. Results and timing can vary on other hardware. The ReportLab generator reads results and figures and exports PDF and editable LaTeX. Recheck the narrative after any changed run. Tahoma renders Urdu on Windows. Set URDU_FONT to a font with Arabic presentation forms on another system.

## Files and references

- [Python modules](src/) for preprocessing, modeling, training, decoding, evaluation and plots. [Tokenizer files](tokenizers/).
- [Results](results/results.json), [test examples](results/translation_examples.csv), [length analysis](results/sentence_length_results.csv).
- [Examples](figures/translation_examples.png), [attention 1](figures/attention_heatmap_1.png), [attention 2](figures/attention_heatmap_2.png), [loss](figures/training_validation_loss.png).
- [Report sources](report/source/) and [requirements](requirements.txt).
- Zhang et al. (2020), [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100). [Helsinki-NLP model](https://huggingface.co/Helsinki-NLP/opus-mt-en-ur). Luong et al. (2015) on attention. Post (2018) on BLEU reporting.
