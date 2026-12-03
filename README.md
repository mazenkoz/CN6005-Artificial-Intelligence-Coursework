# CN6005 Artificial Intelligence – Group Coursework

University of East London, 2026/27

This repository has the code for the three tasks of the CN6005 group coursework. Everything is written in Python and was run on Google Colab. Each notebook has its outputs saved, so the results can be read on GitHub without running anything. Screenshots of all the outputs are also in the `screenshots` folder.

## Repository structure

```
├── Task1_ImageClassification.ipynb
├── Task2_TextMining.ipynb
├── Task3_AIAgent.ipynb
├── datasets/links.txt
├── screenshots/
├── requirements.txt
├── README.txt
└── README.md
```

| File | What it contains |
|---|---|
| `Task1_ImageClassification.ipynb` | Task 1: ANN, baseline CNN and final CNN on the Flowers dataset |
| `Task2_TextMining.ipynb` | Task 2: pre-processing, TF-IDF, K-Means and Sentence-BERT clustering of job adverts |
| `Task3_AIAgent.ipynb` | Task 3: Travel Information Agent and its evaluation |
| `datasets/links.txt` | Links to the two Kaggle datasets and the Task 3 models |
| `screenshots/` | Screenshots of all the outputs of the three notebooks |
| `requirements.txt` | Python libraries needed |
| `README.txt` | The same information as this file, as plain text |

## Results

| Task | What we did | Main result |
|---|---|---|
| 1 – Image classification | ANN, baseline CNN and final CNN on the Flowers "Five Classes" dataset (5 classes, 2,743 images) | Final CNN 72.82% test accuracy (macro F1 0.729) against 49.51% for the ANN (macro F1 0.499), with 41 times fewer parameters |
| 2 – Text mining and clustering | K-Means (K = 6) on 3,000 job adverts with TF-IDF and with Sentence-BERT embeddings | TF-IDF gave tighter clusters (silhouette 0.131 vs 0.086). Sentence-BERT put more fake adverts in one cluster (13.0% vs 10.8%, with 5.4% overall) |
| 3 – AI agent | Travel Information Agent for 5 European cities: Sentence-BERT search over 26 entries + Qwen2.5-1.5B-Instruct | 11/11 travel questions answered with the right information, 3/3 off-topic questions declined |

## How to run

1. Open a notebook on GitHub and click **Open in Colab**.
2. Choose **Runtime → Run all**. A GPU runtime makes Tasks 1 and 3 much faster.

The Kaggle datasets are downloaded inside the notebooks with KaggleHub, so a free Kaggle account is needed. The Task 3 models are downloaded from Hugging Face the first time (about 3 GB). Random seeds are fixed at 42.

To run on your own computer instead:

```bash
pip install -r requirements.txt
jupyter notebook
```

## Notes

- No free Colab GPU was available for the final runs, so Tasks 1 and 3 were run on the CPU. This only changed the run times. In an earlier GPU run the Task 3 agent answered in 0.76 s on average, against about 30 s on the CPU.
- In Task 2, TF-IDF and Sentence-BERT are both scored after reducing them to 50 dimensions, so the comparison between them is fair.

## Datasets

- Flowers "Five Classes" (Kaggle, lara311): https://www.kaggle.com/datasets/lara311/flowers-five-classes
- Real / Fake Job Posting Prediction (Kaggle, Shivam Bansal): https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
