# CN6005 Artificial Intelligence – Group Coursework

Code for the three tasks of the CN6005 group coursework at the University of East London (2026/27). Everything is written in Python and was run on Google Colab. Each notebook has its outputs saved, so you can read the results on GitHub without running anything.

| Task | What we did | Main result |
|---|---|---|
| 1 – Image classification | ANN, baseline CNN and final CNN on the Flowers "Five Classes" dataset (5 classes, 2,743 images) | Final numbers are added once the last CPU run finishes (see the notebook) |
| 2 – Text mining and clustering | K-Means on 3,000 job adverts with TF-IDF and with Sentence-BERT embeddings (K = 6) | TF-IDF gave tighter clusters (silhouette 0.131 vs 0.086). Sentence-BERT put more fake adverts in one cluster (13.0% vs 10.8%, with 5.4% overall) |
| 3 – AI agent | Travel Information Agent for 5 European cities: Sentence-BERT search over 26 entries + Qwen2.5-1.5B-Instruct | 11/11 in-scope questions answered with the right information, 3/3 off-topic questions declined |

## Files

```
Task1_ImageClassification.ipynb   Task 1 notebook with outputs
Task2_TextMining.ipynb            Task 2 notebook with outputs
Task3_AIAgent.ipynb               Task 3 notebook with outputs
scripts/                          the same code as plain .py files
requirements.txt                  Python libraries
datasets/links.txt                links to the datasets and models
```

## How to run

The easiest way is to open a notebook on GitHub, click **Open in Colab**, then choose Runtime → Run all. A GPU runtime makes Tasks 1 and 3 much faster.

To run the scripts on your own computer:

```bash
pip install -r requirements.txt
python scripts/task1_image_classification.py
python scripts/task2_text_mining.py
python scripts/task3_ai_agent.py          # add --chat to talk to the agent
```

The Kaggle datasets are downloaded with KaggleHub, so you need a free Kaggle account. The Task 3 models are downloaded from Hugging Face the first time (about 3 GB). Random seeds are fixed at 42.

## Notes on the final runs

- No free Colab GPU was available for the final runs, so Tasks 1 and 3 were run on the CPU. This only changed the run times. In an earlier GPU run the Task 3 agent answered in 0.76 s on average, against about 30 s on the CPU.
- In Task 2, TF-IDF and Sentence-BERT are both scored after reducing them to 50 dimensions, so the comparison is fair.

## Datasets

- Flowers "Five Classes" (Kaggle, lara311): https://www.kaggle.com/datasets/lara311/flowers-five-classes
- Real / Fake Job Posting Prediction (Kaggle, Shivam Bansal): https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- Task 3 knowledge base: 26 travel entries written by the group, inside `Task3_AIAgent.ipynb`
