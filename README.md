# Named Entity Recognition System

An end-to-end sequence-labeling pipeline that builds NER models from scratch and compares them against a fine-tuned transformer — from a plain LSTM all the way to a BiLSTM+CRF and a fine-tuned DistilBERT — evaluated with entity-level `seqeval` metrics and deployed as an interactive Gradio demo.

## Pipeline

```
LSTM → BiLSTM → BiLSTM + CRF → Fine-tuned Transformer (DistilBERT)
                                        ↓
                        seqeval entity-level evaluation & comparison
                                        ↓
                          Gradio app (color-coded entity highlighting)
```

**Dataset:** [CoNLL-2003](https://huggingface.co/datasets/eriktks/conll2003) (loaded via HuggingFace `datasets`)
**Entity types:** `PER`, `ORG`, `LOC`, `MISC` (IOB2 tagging scheme)

## What's inside

1. **Setup & installs** — dependencies for training, evaluation, and deployment
2. **Data loading & exploration** — CoNLL-2003 via HuggingFace `datasets`
3. **Vocabulary & embeddings** — word-level vocab, character-level vocab (for OOV handling), and pretrained GloVe vectors to initialize the word embedding layer
4. **PyTorch `Dataset` & collation** — aligns word ids, character ids, and label ids per batch
5. **Model architectures** — three custom models sharing the same GloVe + character-CNN embedding front end, differing only in the recurrent/output layer:
   - `LSTM`
   - `BiLSTM`
   - `BiLSTM + CRF` (CRF decoding via `torchcrf`)
6. **Generic training & evaluation loop** — shared training loop with early stopping on validation F1
7. **Training** — trains all three custom architectures
8. **Transformer fine-tuning** — fine-tunes `distilbert-base-cased` for token classification (HuggingFace `Trainer`), with subword-to-label alignment
9. **Model comparison** — entity-level precision/recall/F1/accuracy for all four models, side by side
10. **Gradio deployment** — loads the best transformer checkpoint and highlights detected entities inline in real time

## Results

Entity-level scores on the CoNLL-2003 validation set (via `seqeval`):

| Model               | Precision | Recall | F1     | Accuracy |
|---------------------|-----------|--------|--------|----------|
| **Transformer (BERT)** | 0.880  | 0.899  | **0.889** | 0.978 |
| BiLSTM + CRF         | 0.859     | 0.832  | 0.845  | 0.968    |
| BiLSTM               | 0.824     | 0.837  | 0.831  | 0.969    |
| LSTM                 | 0.728     | 0.761  | 0.744  | 0.957    |

The fine-tuned transformer outperforms all custom architectures. Among the from-scratch models, the CRF layer improves entity **boundary** correctness over plain BiLSTM by learning valid tag transitions (e.g. preventing `I-PER` from directly following `O`) and decoding the globally best-scoring sequence via Viterbi.

## Getting started

The notebook is designed to run top to bottom in Google Colab.

1. Open `ner_system.ipynb` in Colab.
2. Go to **Runtime → Change runtime type → T4 GPU** to speed up training.
3. Run every cell in order (**Runtime → Run all**).

### Dependencies

Installed automatically in the first cell:

```
pytorch-crf transformers datasets evaluate seqeval accelerate gensim gradio
```

## Tech stack

- **PyTorch** — custom LSTM / BiLSTM / BiLSTM+CRF models
- **torchcrf** — CRF layer for sequence decoding
- **GloVe** — pretrained word embeddings
- **HuggingFace `transformers` / `datasets` / `evaluate`** — transformer fine-tuning and dataset loading
- **seqeval** — entity-level (span-level) evaluation
- **Gradio** — interactive web demo

## Demo

The final section launches a Gradio app where you can type free text and see `PER`, `ORG`, `LOC`, and `MISC` entities highlighted inline, using HuggingFace's aggregation pipeline to merge subword predictions into clean entity spans.

## License

Add a license of your choice (e.g. MIT) here.
