from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import great_expectations as gx

# Load dataset with token
dataset = load_dataset("stanfordnlp/imdb", split="train", token="...") #If you wish to run, you may need to insert your own token

# Convert to pandas format
df = dataset.to_pandas()

# Get dataset info
print("Shape:")
print(df.shape)
print("Info:")
print(df.info())
print("Description:")
print(df.describe())

# Show label distribution
print(df['label'].value_counts())
df['label'].value_counts().plot(kind='bar')
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# Show word rarity
words = " ".join(df['text']).lower().split()
common = Counter(words).most_common(10)
plt.bar([w for w, _ in common], [c for _, c in common])
plt.xticks(rotation=45)
plt.title("Common Words")
plt.show()

# Show review length distribution
df['text_length'] = df['text'].str.len()
df['text_length'].plot(kind='hist', bins=50)
plt.title("Distribution of Review Lengths")
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")
plt.show()

# Missing Values heatmap
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.show()

# Correlation heatmap
df['word_count'] = df['text'].str.split().str.len()
corr = df[['label', 'word_count']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# Get GE context
context = gx.get_context()

expectations_results = []

# Check for missing data
expectations_results.append(df['text'].notnull().all())
expectations_results.append(df['label'].notnull().all())

#Check label validity
valid_labels = set([0,1])
expectations_results.append(df['label'].isin(valid_labels).all())

# Check review lengths 
expectations_results.append(df['text_length'].between(1,20000).all())
expectations_results.append(df['word_count'].between(1,10000).all())

# Print results
checks = ["text not null", "label not null", "labels valid", "text length ok", "word count ok"]
for check, result in zip(checks, expectations_results):
    print(f"{check}: {result}")