#!/usr/bin/env python
# coding: utf-8

# # Clustering by Investment Risk
#     
# **RSM338 Lab Report 2**  
# **Ethan Wang, Kevin Yang**  
# **February 14, 2026**  

# In[1]:


# Import Packages
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# ## 1. Exploratory Data Analysis

# ### 1.1 Data Preparation

# Intro data prep

# In[2]:


#Loading Data
df = pd.read_csv("countryriskdata.csv")

df.head()


# In[3]:


#Check for missing values
df.info()
df.isnull().sum()


# After running an initial check, there are no missing values in our data.

# In[4]:


#Check scales of the four features
df.describe()


# Note the scales of the four features. Which feature has the largest range? Which has
# the smallest?

# ### 1.2 Scatter Plot Matrix

# In[5]:


# Plotting Scatter Plot Matrix
sns.pairplot(
    df[['Corruption', 'Peace', 'Legal', 'GDP Growth']],
    plot_kws={'color': 'purple'},
    diag_kws={'color': 'purple'})
plt.show()


# Legal and Corruption, Peace and corruption, Peace and Legal, seem strongest correlated.
# 
# Obvious clusters...
# Outliers...

# ### 1.3 Correlation Matrix

# In[6]:


# Plotting correlation heatmap matrix.
corr_matrix = df[['Corruption', 'Peace', 'Legal', 'GDP Growth']].corr()
plt.figure(figsize=(6,5))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix")
plt.show()


# ### 1.4 Standardizing features

# Explanation.

# ## 2. K-Means Clustering

# $
# \min_{C_1, \dots, C_K} \sum_{k=1}^{K} \sum_{x_i \in C_k} \| x_i - \mu_k \|^2$

# Brief definition of k-means, above is k-means objective function

# ### 2.1 Data Preparation

# In[7]:


# Extract the four features
X = df[['Corruption', 'Peace', 'Legal', 'GDP Growth']]


# In[8]:


# Standardize the features
# using sklearn.preprocessing.StandardScaler.
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Explanation from chat gpt: StandardScaler transforms each variable to:
# 
# Mean = 0
# 
# Standard deviation = 1
# 
# This prevents Corruption (0–100 scale) from dominating Peace (1–5 scale)

# ### 2.2 The Elbow Method

# In[9]:


from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

wcss = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(6,5))
plt.plot(range(1, 11), wcss, marker='o', color = 'purple')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.title('Elbow Method')
plt.show()


# Elbow method, I decided to chose 3 clusters.

# ### 2.3 K-Means modelling

# #### 2.3.1 Fitting the Model
# We will now fit a K-Means model with 3 clusters, which we determined using the elbow method.

# In[10]:


# Fitting KMeans 3 Clusters.
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_scaled)

# Cluster labels
df['Cluster'] = kmeans.labels_


# #### 2.3.2 K-Means Cluster Analysis

# In[11]:


# Cluster centers (in standardized units)
centroids = pd.DataFrame(
    kmeans.cluster_centers_,
    columns=['Corruption', 'Peace', 'Legal', 'GDP Growth']
)
centroids


# Brief interpretation of each cluster.

# We can proceed to analyze the specific countries in each cluster.

# In[12]:


for cluster in sorted(df['Cluster'].unique()):
    print(f"\nCluster {cluster}:")
    print(df[df['Cluster'] == cluster]['Country'].values)


# Do the groupings make intuitive sense? Identify 2–3
# countries in each cluster and briefly explain why their placement seems reasonable (or surprising) given what you know about those countries.

# ### 2.4 Silhouette Score

# In[13]:


#Calculate and plot the Silhouette scores
from sklearn.metrics import silhouette_score

silhouette_scores = []

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    silhouette_scores.append(score)

plt.figure(figsize=(6,5))
plt.plot(range(2, 11), silhouette_scores, marker='o',
        color = 'purple')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis")
plt.show()


# K = 2 has the highest silhouette score. 
# 
# According to the silhouette analysis, what is the optimal number of clusters? Does this agree with your elbow method result? If the two methods disagree, which would you trust more in this context, and why?

# ## 3 Hierarchical Clustering

# In[ ]:





# Brief definition of Hierarchical Clustering

# ### 3.1 Agglomerative Hierarchical Clustering

# We will now use Ward's linkage to perform agglomerative hierarchical clustering on the standardized data. To visualize the merging process, we will plot a dendrogram.

# In[14]:


from scipy.cluster.hierarchy import linkage, dendrogram
# Ward linkage
Z = linkage(X_scaled, method='ward')
#Plot the dendrogram
plt.figure(figsize=(10,6))
dendrogram(Z, leaf_rotation=90)
plt.title("Hierarchical Clustering Dendrogram (Ward)")
plt.xlabel("Countries")
plt.ylabel("Distance")
plt.show()


# At what height would you cut the tree to get the same number of clusters as your K-Means solution?
# Cut at 11 to get 3 clusters.
# 
# Are there any large “gaps” in the dendrogram that suggest a natural number of clusters?

# ### 3.2 Form Clusters based on Dendrogram

# #### 3.2.1 Forming Hierarchal Clusters

# In[15]:


from scipy.cluster.hierarchy import fcluster

# Force 3 clusters
hier_labels = fcluster(Z, t=3, criterion='maxclust')

df['HierCluster'] = hier_labels
for cluster in sorted(df['HierCluster'].unique()):
    print(f"\nHierarchical Cluster {cluster}:")
    print(df[df['HierCluster'] == cluster]['Country'].values)


# #### 3.2.2 Hierarchical Cluster Analysis

# To see how the new clusters we have produced through hierarchical clustering are different from K-means, we must map the hierarchical clusters to the k-means clusters. To do this, for each hierarchical cluster, we assign it the KMeans label that appears most often inside it. Through this mapping, we are able to then see how many countries were assigned to the same cluster and how many were assigned to different clusters.

# In[16]:


# Create mapping from hierarchical to KMeans labels
mapping = (
    df.groupby('HierCluster')['Cluster']
      .agg(lambda x: x.value_counts().idxmax())
      .to_dict()
)
mapping


# In[17]:


df['HierCluster_aligned'] = df['HierCluster'].map(mapping)
same_assignment = (df['Cluster'] == df['HierCluster_aligned']).sum()
same_assignment


# After the mapping, we find that 101 out of the 122 countries have been assigned to the same cluster by both methods.

# In[18]:


print(df.loc[
    df['Cluster'] != df['HierCluster_aligned'],
    'Country'
].values)


# The above outputs all 21 countries that were assigned to a different cluster.
# 
# Identify any countries that are assigned to different clusters. Can you explain why these countries might be “borderline” cases?

# ### 3.3 K-Means v.s. Hierarchical Clustering

# Briefly discuss the tradeoffs between K-Means and hierarchical clustering. When might you prefer one over the other?

# ## 4 Interpretation and Investment Implications

# ### 4.1 Risk Ranking

# In[19]:


centroids


# We will now create a risk ranking of the clusters from lowest risk to highest risk, using the K-means clusters. From the table, we are able to get the cluster centers for all four measures.
# 
# From chat gpt:
# Based on the cluster centroids, Cluster 1 represents the lowest-risk group, characterized by strong legal institutions, low corruption, and high levels of peace. Cluster 0 appears to represent moderate-risk countries with mixed institutional strength but relatively solid economic growth. Cluster 2 represents the highest-risk group, with weak legal systems, high corruption, low peace levels, and poor economic performance.

# ### 4.2 Institutional Investing Applications

# In[ ]:




