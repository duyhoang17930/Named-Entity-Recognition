<p align="center">
  <img src=".github/assets/banner.svg" alt="News NER: from raw news headlines to a trained entity tagger" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Transformers-DistilBERT-FFB000?style=flat-square&logo=huggingface&logoColor=white" alt="Transformers DistilBERT">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow Keras">
  <img src="https://img.shields.io/badge/F1-0.846-7C3AED?style=flat-square" alt="F1 0.846">
</p>

<p align="center">
  <a href="#-results">Results</a> ·
  <a href="#-pipeline">Pipeline</a> ·
  <a href="CK/models_documentation.md">Model details</a>
</p>

<p align="center">
  <img src="https://skillicons.dev/icons?i=py,pytorch,tensorflow,sklearn" alt="Built with py, pytorch, tensorflow, sklearn">
</p>

This project builds a named entity recognizer for English news from scratch: it crawls articles, cleans and labels the
sentences, trains two models and compares them.

```text
Joe Biden   met  Donald Trump  in  Washington D.C.  on  Monday
└ PERSON ┘       └─ PERSON ─┘      └──── GPE ────┘      └ DATE ┘
```

## 📊 Results

Measured on 312 held-out sentences (weighted average over entities).

| Model | F1 | Precision | Recall |
| --- | :-: | :-: | :-: |
| **DistilBERT**, fine-tuned | **0.846** | 0.854 | 0.839 |
| BiLSTM with attention | 0.746 | 0.782 | 0.718 |

<p align="center">
  <img src="CK/charts/model_comparison.png" width="49%" alt="F1, precision and recall of both models">
  <img src="CK/charts/entity_distribution.png" width="49%" alt="Number of entities of each type">
</p>

DistilBERT does well on dates (F1 0.96), money (0.97) and countries or cities (0.93). It struggles with rare types:
quantities score 0.29, and `LAW`, `LANGUAGE` and `TIME`, with one test example each, score 0.

> [!NOTE]
> Labels were produced with spaCy and then corrected with rules and word lists, so the scores measure agreement with
> those labels, not with fully hand-checked data. The notebooks call the second model "BiLSTM+CRF", but it has no CRF layer.

## 🔄 Pipeline

```mermaid
flowchart LR
  A["1. Crawl<br/>Google News"] --> B["2. Clean<br/>3,680 → 3,113 sentences"]
  B --> C["3. Encode"]
  C --> D["4. Label<br/>spaCy, then rules"]
  D --> E["5. Train<br/>DistilBERT, BiLSTM"]
  E --> F["6. Evaluate"]
  F --> G["7. Predict"]
```

| Step | Notebook |
| --- | --- |
| Crawl | [`CK/Day1_Crawl.ipynb`](CK/Day1_Crawl.ipynb) |
| Clean | [`CK/Day2_Preprocess.ipynb`](CK/Day2_Preprocess.ipynb) |
| Encode | [`CK/Day3_Encode.ipynb`](CK/Day3_Encode.ipynb) |
| Label and relabel | [`CK/Day4_AutoLabel.ipynb`](CK/Day4_AutoLabel.ipynb), [`CK/Day4.5_Relabel.ipynb`](CK/Day4.5_Relabel.ipynb) |
| Train DistilBERT | [`CK/Day5_Train.ipynb`](CK/Day5_Train.ipynb) |
| Train BiLSTM | [`CK/Day5_5_BiLSTM_CRF_Improved.ipynb`](CK/Day5_5_BiLSTM_CRF_Improved.ipynb) |
| Evaluate | [`CK/Day6_Results.ipynb`](CK/Day6_Results.ipynb) |
| Predict | [`CK/Day7_Prediction.ipynb`](CK/Day7_Prediction.ipynb) |

## 🏷️ Entity types

`PERSON` `ORG` `GPE` `LOC` `NORP` `FAC` `PRODUCT` `WORK_OF_ART` `LAW` `LANGUAGE` `DATE` `TIME` `MONEY` `QUANTITY`
`ORDINAL` `CARDINAL`

## 🚀 Run it

Open the notebooks in `CK/` in order. They use absolute paths such as `D:/Python/NLP/CK/`, so change those to your own
folder first. A GPU is recommended for DistilBERT.
