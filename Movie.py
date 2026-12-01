#!/usr/bin/env python
# coding: utf-8

# In[20]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os                                                    

sns.set_style("whitegrid") 
df=pd.read_csv("C:\\Users\\Dell\\Downloads\\IMDB Dataset.csv\\IMDB Dataset.csv")


# In[21]:


df.head()


# In[29]:


df.tail()


# In[6]:


df.shape


# In[7]:


df.info()


# In[8]:


df.describe()


# In[9]:


df.isnull().sum()


# In[22]:


df.duplicated().sum()


# In[23]:


df['sentiment'].value_counts()


# In[26]:


df['sentiment'].value_counts(normalize=True) * 100


# In[31]:


sns.countplot(data=df, x='sentiment')
plt.title('Sentiment Distribution')
plt.xlabel('Sentiment') 
plt.ylabel('Count') 
plt.show()


# sns.countplot(data=df, x='sentiment')
# 
# plt.title('Sentiment Distribution')
# plt.xlabel('Sentiment')
# plt.ylabel('Count')
# plt.show()

# In[15]:


df['review_length'] = df['review'].apply(len)

sns.boxplot(data=df, x='sentiment', y='review_length')

plt.title('Review Length by Sentiment')
plt.xlabel('Sentiment')
plt.ylabel('Review Length')
plt.show()


# In[24]:


df['review_length'] = df['review'].apply(len)

sns.histplot(data=df, x='review_length', bins=50)

plt.title('Review Length Distribution')
plt.xlabel('Review Length')
plt.ylabel('Frequency')
plt.show()


# In[25]:


df.groupby('sentiment')['review_length'].describe()


# In[ ]:


#day--------3


# In[ ]:





# In[27]:


import re

def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    return text

df['cleaned_review'] = df['review'].apply(clean_text)

df[['review', 'cleaned_review']].head()


# In[ ]:


#Day----4


# In[ ]:





# In[28]:


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X = df['cleaned_review']
y = df['sentiment'].map({
    'positive': 1,
    'negative': 0
})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

tfidf = TfidfVectorizer(max_features=10000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

print("Accuracy:", model.score(X_test_tfidf, y_test))


# In[ ]:




