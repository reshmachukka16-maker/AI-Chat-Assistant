
import re
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

def tokenize_and_stem(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return [stemmer.stem(word) for word in words]
