"""CN6005 Task 2 - Text mining and clustering of real and fake job adverts (TF-IDF and Sentence-BERT).
Converted from the Colab notebook. Run: python scripts/task2_text_mining.py
Figures are shown on screen.
"""

# # CN6005 – Task 2: Text Mining and Document Clustering
# **Dataset:** Real / Fake Job Posting Prediction (Kaggle, Shivam Bansal) – https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
#
# We cluster job adverts with TF-IDF + K-Means and Sentence-BERT + K-Means, following the module's clustering and news clustering labs. Full explanations are in the report.

# ## 2.1 Dataset Selection and Exploration

# ### 2.1.1 Load the dataset
# We download the CSV from Kaggle and look at its size and first rows.

import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

path = kagglehub.dataset_download("shivamb/real-or-fake-fake-jobposting-prediction")
df = pd.read_csv(path + "/fake_job_postings.csv")

print(df.shape)
df.head()

# ### 2.1.2 Columns and missing values
# We check the column types and how much of each column is empty.

df.info()

# Missing values in each column
print(df.isnull().sum())

# ### 2.1.3 Real vs fake adverts
# We check how many adverts are fake. This label is not used for clustering, only to analyse the clusters later.

print(df["fraudulent"].value_counts())

sns.countplot(x=df["fraudulent"])
plt.xticks([0, 1], ["Real", "Fake"])
plt.title("Real vs Fake Job Adverts")
plt.show()

# ### 2.1.4 Combine the text and check advert length
# We join the main text columns into one document per advert.

text_cols = ["title", "company_profile", "description", "requirements", "benefits"]
df[text_cols] = df[text_cols].fillna("")
df["text"] = df[text_cols].agg(" ".join, axis=1)

df["word_count"] = df["text"].str.split().str.len()
print(df["word_count"].describe())

sns.histplot(df["word_count"], bins=50)
plt.title("Words per Job Advert")
plt.xlabel("Number of words")
plt.show()

# ### 2.1.5 Take a sample
# As in the news clustering lab, we use a random sample of 3,000 documents so the code runs faster.

sample_size = 3000
df_sample = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

documents = df_sample["text"].tolist()
true_labels = df_sample["fraudulent"].tolist()

print("Number of documents:", len(documents))
print("Fake adverts in sample:", sum(true_labels))
print("\nExample document:\n", documents[0][:300])

# ## 2.2 Text Pre-processing

# ### 2.2.1 Set up NLTK
# We load the stop-word list, tokeniser and lemmatiser.

import re
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ### 2.2.2 Example of each step
# We show each pre-processing step on part of one advert.

example = documents[0][:200]
print("Original:\n", example)

step1 = example.lower()
print("\n1. Lowercase:\n", step1)

step2 = re.sub(r'#\w+#', ' ', step1)          # remove #URL_...# / #EMAIL_...# placeholders
step2 = re.sub(r'&\w+;', ' ', step2)          # remove HTML codes such as &amp;
step2 = re.sub(r'[^a-z\s]', ' ', step2)       # remove punctuation, numbers and symbols
print("\n2. Punctuation removed:\n", step2)

step3 = word_tokenize(step2)
print("\n3. Tokens:\n", step3)

step4 = [w for w in step3 if w not in stop_words and len(w) > 2]
print("\n4. Stop words removed:\n", step4)

step5 = [lemmatizer.lemmatize(w) for w in step4]
print("\n5. Lemmatised:\n", step5)

# ### 2.2.3 Clean all documents
# We apply the same steps to every advert.

def preprocess(text):
    text = text.lower()
    text = re.sub(r'#\w+#', ' ', text)
    text = re.sub(r'&\w+;', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

clean_docs = [preprocess(d) for d in documents]

print("Before:", documents[1][:200])
print("\nAfter:", clean_docs[1][:200])
print("\nAverage words before:", round(sum(len(d.split()) for d in documents) / len(documents)))
print("Average words after: ", round(sum(len(d.split()) for d in clean_docs) / len(clean_docs)))

# ## 2.3 Feature Extraction Using TF-IDF

# ### 2.3.1 Generate TF-IDF vectors
# Each advert becomes a vector of TF-IDF scores.

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=5000, min_df=5, max_df=0.8)
tfidf = vectorizer.fit_transform(clean_docs)
terms = vectorizer.get_feature_names_out()

print("TF-IDF shape:", tfidf.shape)

# ### 2.3.2 Key terms in the dataset
# We find the terms with the highest average TF-IDF score.

import numpy as np

mean_scores = np.asarray(tfidf.mean(axis=0)).ravel()
top_terms = pd.Series(mean_scores, index=terms).sort_values(ascending=False).head(20)
print(top_terms)

top_terms.plot(kind="barh", figsize=(8, 6))
plt.gca().invert_yaxis()
plt.title("Top 20 Terms by Average TF-IDF Score")
plt.xlabel("Average TF-IDF score")
plt.show()

# ### 2.3.3 Key terms in one advert
# We show the highest scoring terms for a single advert.

doc_scores = pd.Series(tfidf[0].toarray().ravel(), index=terms)
print("Job title:", df_sample["title"][0])
print(doc_scores.sort_values(ascending=False).head(10))

# ## 2.4 Document Clustering Using K-Means

# ### 2.4.1 Elbow method
# As in the clustering lab, we use KElbowVisualizer to look for a suitable K.

# Run in Colab first: pip install -q yellowbrick

from sklearn.cluster import KMeans
from yellowbrick.cluster import KElbowVisualizer

model = KMeans(random_state=42, n_init=10)
visualizer = KElbowVisualizer(model, k=(2, 12), timings=False).fit(tfidf.toarray())
visualizer.show()

# ### 2.4.2 Silhouette score
# We also check the silhouette score for each K.

from sklearn import metrics

sil_scores = []
for k in range(2, 12):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(tfidf)
    sil_scores.append(metrics.silhouette_score(tfidf, km.labels_))

plt.plot(range(2, 12), sil_scores, marker="o")
plt.title("Silhouette Score for each K (TF-IDF)")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Silhouette score")
plt.show()

# ### 2.4.3 Final K-Means model
# We train K-Means with the K chosen from the two plots.

from collections import Counter

k = 6   # elbow at K = 6, and the silhouette score makes its biggest jump up to K = 6

kmeans_tfidf = KMeans(n_clusters=k, random_state=42, n_init=20)
tfidf_labels = kmeans_tfidf.fit_predict(tfidf)

print("Cluster sizes:", Counter(tfidf_labels))

# ### 2.4.4 Interpret the clusters
# We look at the top words of each cluster centre and some job titles.

order = kmeans_tfidf.cluster_centers_.argsort()[:, ::-1]
df_sample["TFIDF_Cluster"] = tfidf_labels

for i in range(k):
    print(f"\nCluster {i}:", ", ".join(terms[j] for j in order[i, :10]))
    print("  Example titles:", df_sample[df_sample.TFIDF_Cluster == i]["title"].head(5).tolist())

# ### 2.4.5 Visualise the clusters
# We use PCA to plot the clusters in 2D.

from sklearn.decomposition import PCA

tfidf_2d = PCA(n_components=2, random_state=42).fit_transform(tfidf.toarray())

plt.figure(figsize=(10, 7))
sns.scatterplot(x=tfidf_2d[:, 0], y=tfidf_2d[:, 1], hue=tfidf_labels, palette="tab10", alpha=0.7)
plt.title("TF-IDF Clusters (PCA)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.show()

# ### 2.4.6 Fake adverts in each cluster
# We compare the clusters with the real/fake label.

ct = pd.crosstab(tfidf_labels, true_labels)
ct.columns = ["Real", "Fake"]

sns.heatmap(ct, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Advert type")
plt.ylabel("Cluster")
plt.title("Real and Fake Adverts per Cluster (TF-IDF)")
plt.show()

print("Fake % per cluster:")
print((ct["Fake"] / ct.sum(axis=1) * 100).round(2))

# ### 2.4.7 Cluster quality
# We measure cluster quality with the same three scores as the news clustering lab. TF-IDF is first reduced to 50 dimensions, like the Sentence-BERT embeddings, so the two methods are compared in the same kind of space.

from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

# Reduce TF-IDF to 50 dimensions (TruncatedSVD works like PCA on sparse data),
# the same size as the Sentence-BERT embeddings in 2.5, so both are scored fairly
tfidf_50 = normalize(TruncatedSVD(n_components=50, random_state=42).fit_transform(tfidf))
print("TF-IDF reduced to:", tfidf_50.shape)

tfidf_scores = {
    "Silhouette": metrics.silhouette_score(tfidf_50, tfidf_labels),
    "Calinski-Harabasz": metrics.calinski_harabasz_score(tfidf_50, tfidf_labels),
    "Davies-Bouldin": metrics.davies_bouldin_score(tfidf_50, tfidf_labels),
}
for name, score in tfidf_scores.items():
    print(f"{name:20}: {score:.3f}")

# ## 2.5 Transformer-Based Embeddings and Comparison

# ### 2.5.1 Sentence-BERT embeddings
# As in the news clustering lab, we encode the raw adverts with all-MiniLM-L6-v2.

# Run in Colab first: pip install -q sentence-transformers

from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(documents, show_progress_bar=True, batch_size=64)
print("Embedding shape:", embeddings.shape)

# ### 2.5.2 Normalise and reduce with PCA
# We normalise the embeddings and reduce them to 50 dimensions.

from sklearn.preprocessing import normalize

embeddings = normalize(embeddings)

pca = PCA(n_components=50, random_state=42)
embeddings_pca = pca.fit_transform(embeddings)
print("Variance kept:", round(pca.explained_variance_ratio_.sum() * 100, 1), "%")

# ### 2.5.3 K-Means on the embeddings
# We check the elbow and use the same K as TF-IDF for a fair comparison.

visualizer = KElbowVisualizer(KMeans(random_state=42, n_init=10), k=(2, 12), timings=False).fit(embeddings_pca)
visualizer.show()

kmeans_sbert = KMeans(n_clusters=k, random_state=42, n_init=20)
sbert_labels = kmeans_sbert.fit_predict(embeddings_pca)
print("Cluster sizes:", Counter(sbert_labels))

# ### 2.5.4 Interpret and visualise
# We look at job titles, fake adverts and a PCA plot for each cluster.

df_sample["SBERT_Cluster"] = sbert_labels
for i in range(k):
    print(f"\nCluster {i}:", df_sample[df_sample.SBERT_Cluster == i]["title"].head(8).tolist())

ct2 = pd.crosstab(sbert_labels, true_labels)
ct2.columns = ["Real", "Fake"]
sns.heatmap(ct2, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Advert type")
plt.ylabel("Cluster")
plt.title("Real and Fake Adverts per Cluster (Sentence-BERT)")
plt.show()
print("Fake % per cluster:")
print((ct2["Fake"] / ct2.sum(axis=1) * 100).round(2))

plt.figure(figsize=(10, 7))
sns.scatterplot(x=embeddings_pca[:, 0], y=embeddings_pca[:, 1], hue=sbert_labels, palette="tab10", alpha=0.7)
plt.title("Sentence-BERT Clusters (PCA)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.show()

# ### 2.5.5 Cluster quality
# We calculate the same three scores for the Sentence-BERT clusters.

sbert_scores = {
    "Silhouette": metrics.silhouette_score(embeddings_pca, sbert_labels),
    "Calinski-Harabasz": metrics.calinski_harabasz_score(embeddings_pca, sbert_labels),
    "Davies-Bouldin": metrics.davies_bouldin_score(embeddings_pca, sbert_labels),
}
for name, score in sbert_scores.items():
    print(f"{name:20}: {score:.3f}")

# ## 2.6 Conclusions and Recommendations

# ### 2.6.1 Comparison table
# We put the results of both methods side by side.

from sklearn.metrics import adjusted_rand_score

comparison = pd.DataFrame({
    "TF-IDF + K-Means": tfidf_scores,
    "Sentence-BERT + K-Means": sbert_scores
}).round(3)

comparison.loc["Highest fake % in a cluster"] = [
    round((ct["Fake"] / ct.sum(axis=1) * 100).max(), 2),
    round((ct2["Fake"] / ct2.sum(axis=1) * 100).max(), 2)
]
print(comparison)

print("\nAgreement between the two clusterings (ARI):",
      round(adjusted_rand_score(tfidf_labels, sbert_labels), 3))

# ### 2.6.2 Checking the results with other random seeds
# K-Means starts from random centres, so we repeat both methods with three other seeds to see which results are stable.

rows = []
for seed in [0, 1, 2]:
    t_lab = KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(tfidf)
    s_lab = KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(embeddings_pca)
    t_ct = pd.crosstab(t_lab, true_labels)
    s_ct = pd.crosstab(s_lab, true_labels)
    rows.append({
        "Seed": seed,
        "TF-IDF silhouette": metrics.silhouette_score(tfidf_50, t_lab),
        "SBERT silhouette": metrics.silhouette_score(embeddings_pca, s_lab),
        "TF-IDF highest fake %": (t_ct[1] / t_ct.sum(axis=1) * 100).max(),
        "SBERT highest fake %": (s_ct[1] / s_ct.sum(axis=1) * 100).max(),
    })

print(pd.DataFrame(rows).round(3))

# ### 2.6.3 Conclusion
# Both methods found the same broad job areas, such as software and web, sales and home working, customer service and teaching abroad. They still grouped many adverts differently (ARI 0.26).
#
# TF-IDF gave tighter clusters (silhouette 0.131 against 0.086, Davies-Bouldin 2.19 against 2.83), and this was the same for all three seeds. Calinski-Harabasz was a bit higher for Sentence-BERT (175 against 155).
#
# Sentence-BERT put more fake adverts together. Its most-fake cluster (admin and home-based jobs) was 13.0% fake, against 10.8% for TF-IDF (sales and home working) and 5.4% in the whole sample (161 of 3,000). This also held for all three seeds.
#
# For clear job groups that are easy to explain, we would use TF-IDF, because every cluster has its own keywords. For spotting suspicious adverts, Sentence-BERT is more useful because it groups adverts by meaning. All the silhouette scores are low, so job adverts overlap a lot and do not split into sharp groups.
