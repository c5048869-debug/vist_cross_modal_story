# VIST Story Prediction With Cross-Modal Gated Attention

## 1. Project Overview

This project implements a multimodal story prediction system using the VIST Story-in-Sequence dataset. The task is to use the first four image-text pairs in a visual story and predict the fifth story sentence.

The main contribution is an architectural modification called:

**Cross-Modal Gated Attention + Bidirectional GRU**

Instead of simply concatenating image and text embeddings, the proposed model learns cross-modal alignment between visual and textual information before temporal story modelling.

## 2. Repository Structure

```text
vist_cross_modal_story/
|-- README.md
|-- experiments.ipynb
|-- config.yaml
|-- requirements.txt
|-- src/
|   |-- __init__.py
|   |-- model.py
|   |-- train.py
|   `-- utils.py
`-- results/
    `-- .gitkeep
```

## 3. Dataset

The project uses the VIST dataset from:

https://visionandlanguage.net/VIST/dataset.html

The downloaded files are:

- `SIS-with-labels.tar.gz`: story-in-sequence annotations.
- `DII-with-labels.tar.gz`: description-in-isolation annotations.

The main practical task uses the SIS split:

- `sis/train.story-in-sequence.json`
- `sis/val.story-in-sequence.json`
- `sis/test.story-in-sequence.json`

Each story contains a sequence of images and corresponding story sentences. In this implementation, the model receives the first four image-sentence pairs and predicts the fifth sentence.

## 4. Baseline Approach

A simple baseline for this task is:

1. Encode each image using a CNN.
2. Encode each sentence using an RNN.
3. Concatenate the image and text embeddings.
4. Pass the sequence through a GRU.
5. Decode the next story sentence.

The limitation of this baseline is that it assumes visual and textual features are already aligned. In practice, story data is more complex: a sentence may refer to visual content indirectly, and important entities may carry across frames.

## 5. Proposed Architectural Modification

The proposed model replaces simple concatenation with a **Cross-Modal Gated Attention** module.

The model has four main parts:

1. **Image Encoder**
   - A ResNet18 image encoder extracts visual features from each input frame.
   - The features are projected into a shared latent space.

2. **Text Encoder**
   - A bidirectional GRU encodes each story sentence.
   - Each sentence is represented as a latent text embedding.

3. **Cross-Modal Gated Attention**
   - Visual embeddings attend to textual embeddings.
   - Textual embeddings attend back to visual embeddings.
   - A learned gate controls how much information comes from each modality.

4. **Temporal Story Model**
   - A bidirectional GRU processes the fused multimodal sequence.
   - An attention pooling layer summarizes the four-step story context.
   - A GRU decoder generates the predicted fifth sentence.

This is a meaningful architectural improvement because multimodal fusion happens through learned attention rather than fixed concatenation.

## 6. Why This Modification Can Improve Performance

The baseline concatenation method treats image and text vectors as independent features placed side by side. It does not explicitly learn which words relate to which visual frames.

The proposed cross-modal attention model is better suited to VIST because:

- it learns alignment between images and sentences;
- it allows visual context to influence text representations;
- it allows textual context to influence visual representations;
- the gate can reduce the effect of a weak or noisy modality;
- the bidirectional GRU captures story context from both temporal directions.

This should improve story coherence and next-sentence prediction because the model can focus on relevant multimodal evidence before generating the output sentence.

## 7. Training Configuration

The main hyperparameters are stored in `config.yaml`.

Example settings used for an initial run:

```yaml
data:
  max_train_stories: 600
  max_val_stories: 150
  max_test_stories: 150

model:
  variant: cross_modal
  embedding_dim: 128
  latent_dim: 256
  temporal_hidden_dim: 256
  decoder_hidden_dim: 256
  num_heads: 4
  dropout: 0.2

train:
  batch_size: 8
  epochs: 5
  lr: 0.0003
```

For a quick test, smaller values can be used:

```yaml
data:
  max_train_stories: 50
  max_val_stories: 20
  max_test_stories: 20

train:
  batch_size: 4
  epochs: 1
```

## 8. Evaluation Metrics

The system reports the following metrics:

- **Training loss**: cross-entropy loss on generated tokens.
- **Validation loss**: cross-entropy loss on validation stories.
- **Token accuracy**: percentage of correctly predicted non-padding tokens.
- **BLEU-2**: simple n-gram overlap between generated and reference sentences.
- **Gate mean**: average value of the learned cross-modal gate.

These metrics allow comparison between the baseline and the proposed cross-modal model.

## 9. Results

Fill this table after training has completed. The values can be copied from `results/metrics.csv` and `results/final_metrics.json`.

| Model | Train Loss | Validation Loss | Validation Token Accuracy | Validation BLEU-2 | Test BLEU-2 |
|---|---:|---:|---:|---:|---:|
| Baseline concat-GRU | TODO | TODO | TODO | TODO | TODO |
| Cross-modal gated attention | TODO | TODO | TODO | TODO | TODO |

Example result sentence to complete:

> The proposed cross-modal gated attention model achieved a validation BLEU-2 score of **TODO**, compared with **TODO** for the baseline. This suggests that explicitly learning image-text alignment improves multimodal story prediction.

## 10. Ablation Study

An ablation study is included by switching the model type in `config.yaml`.

For the proposed model:

```yaml
model:
  variant: cross_modal
```

For the baseline:

```yaml
model:
  variant: baseline
```

Both models should be trained with the same data limits, batch size, learning rate, and number of epochs. This makes the comparison fair.

## 11. How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the downloaded VIST archives here:

```text
data/raw/SIS-with-labels.tar.gz
data/raw/DII-with-labels.tar.gz
```

Run the experiment:

```bash
python src/train.py --config config.yaml
```

Outputs are saved in:

```text
results/
```

Important output files:

- `results/metrics.csv`
- `results/final_metrics.json`
- `results/sample_predictions.txt`
- `results/test_sample_predictions.txt`
- `results/best_model.pt`

## 12. Conclusion

This project implemented a multimodal sequence prediction model for the VIST dataset. The main innovation was replacing simple image-text concatenation with Cross-Modal Gated Attention and a bidirectional temporal GRU.

The proposed architecture is more suitable for visual storytelling because it learns explicit relationships between image features and sentence features before predicting the next story sentence. The ablation setup allows the modified architecture to be compared directly against a simpler concat-GRU baseline.

## 13. Future Work

Possible extensions include:

- using a transformer decoder instead of a GRU decoder;
- fine-tuning the CNN image encoder instead of freezing it;
- adding stronger language metrics such as METEOR, ROUGE-L, or CIDEr;
- adding entity consistency metrics for story coherence;
- training on a larger subset of the VIST dataset.
