CN6005 Artificial Intelligence - Group Coursework
University of East London, 2026/27

This repository has the code for the three tasks of the CN6005 group
coursework. Everything is written in Python and was run on Google Colab.
Each notebook has its outputs saved, so the results can be read on GitHub
without running anything. Screenshots of all the outputs are also in the
screenshots folder.


FILES
-----
Task1_ImageClassification.ipynb   Task 1: flower image classification (ANN vs CNN)
Task2_TextMining.ipynb            Task 2: clustering job adverts (TF-IDF vs Sentence-BERT)
Task3_AIAgent.ipynb               Task 3: Travel Information Agent
datasets/links.txt                links to the datasets and models we used
screenshots/                      screenshots of the outputs of each notebook
requirements.txt                  Python libraries needed
README.txt                        this file
README.md                         the same information, shown on the GitHub front page


WHAT EACH TASK DOES
-------------------
Task 1 - Image classification
  Flowers "Five Classes" dataset from Kaggle (daisy, dandelion, rose,
  sunflower, tulip), 2,743 images after removing duplicates. We trained an
  ANN, a baseline CNN and a final CNN with data augmentation, then compared
  them on the test set.
  Result: the final CNN reached 72.82% test accuracy (macro F1 0.729)
  against 49.51% for the ANN (macro F1 0.499), with 41 times fewer
  parameters. Most of its mistakes were between roses and tulips.

Task 2 - Text mining and clustering
  Real / Fake Job Posting dataset from Kaggle. A sample of 3,000 adverts was
  cleaned with NLTK and clustered with K-Means (K = 6), once with TF-IDF
  vectors and once with Sentence-BERT embeddings.
  Result: TF-IDF gave tighter clusters (silhouette 0.131 against 0.086).
  Sentence-BERT put more of the fake adverts into one cluster (13.0% fake
  against 10.8%, while the whole sample is 5.4% fake).

Task 3 - AI agent
  A Travel Information Agent for five European cities. It searches a
  knowledge base of 26 entries with Sentence-BERT and writes the answer with
  Qwen2.5-1.5B-Instruct. It refuses questions outside travel.
  Result: 11 of 11 travel questions answered with the right information and
  3 of 3 off-topic questions declined.


HOW TO RUN
----------
1. Open a notebook on GitHub and click "Open in Colab".
2. Choose Runtime > Run all. A GPU runtime makes Tasks 1 and 3 much faster.

The Kaggle datasets are downloaded inside the notebooks with KaggleHub, so
a free Kaggle account is needed. The Task 3 models are downloaded from
Hugging Face the first time (about 3 GB). Random seeds are fixed at 42.

To run on your own computer instead:
  pip install -r requirements.txt
  then open the notebooks in Jupyter.


NOTES
-----
- No free Colab GPU was available for the final runs, so Tasks 1 and 3 were
  run on the CPU. This only changed the run times. In an earlier GPU run the
  Task 3 agent answered in 0.76 s on average, against about 30 s on the CPU.
- In Task 2, TF-IDF and Sentence-BERT are both scored after reducing them to
  50 dimensions, so the comparison between them is fair.
