import pandas as pd
import re
import string
import nltk
import json
from tqdm import tqdm
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

nltk.download('punkt')
nltk.download('punkt_tab')  
nltk.download('stopwords')

# impor dataset
df = pd.read_csv("ulasan_whatsapp.csv")

# tampilkan 10 data pertama
print(df.head(10))

# membuka slang_dictionary
with open("slang_dict.json", "r", encoding="utf-8") as f:
    slang_dict = json.load(f)
    
def normalize_slang(text, slang_dict):
    words = word_tokenize(text)
    normalized_words = [slang_dict.get(word, word) for word in words]
    return ' '.join(normalized_words)

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def preprocess_text(text):

    # Lowercasing
    text = text.lower()

    # Normalize slang and abbreviations
    text = normalize_slang(text, slang_dict)

    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # Tokenize the text
    tokens = word_tokenize(text)

    # Remove stopwords
    custom_stopwords = set(stopwords.words('indonesian'))
    tokens = [word for word in tokens if word not in custom_stopwords]

    # Stemming
    tokens = [stemmer.stem(word) for word in tokens]

    # Join the tokens back into a single string
    return ' '.join(tokens)

print("\n Preprocessing data")
tqdm.pandas()
df["cleaned_content"] = df["content"].astype(str).progress_apply(preprocess_text)

df.to_csv("ulasan_whatsapp_cleaned.csv", index=False, encoding="utf-8")
print("\n✅ Preprocessing selesai")

print("\nContoh Sebelum & Sesudah Preprocessing")
print(df[["content", "cleaned_content"]].head(10))