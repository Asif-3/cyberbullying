"""
Module 2: Data Preprocessing Module
Cleans and prepares raw social media text for model inference.
"""
import re
import string
import html
import nltk

# Download NLTK data
for pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']:
    try:
        nltk.data.find(f'tokenizers/{pkg}' if 'punkt' in pkg else f'corpora/{pkg}' if pkg in ['stopwords','wordnet'] else f'taggers/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


class TextPreprocessor:
    """Preprocesses social media text for cyberbullying detection."""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
        keep = {'not','no','nor','never','neither','nobody','nothing','hardly','barely','scarcely'}
        self.stop_words -= keep

        self.slang_map = {
            'u':'you','ur':'your','r':'are','b':'be','y':'why','n':'and',
            'pls':'please','plz':'please','thx':'thanks','bc':'because',
            'idk':'i do not know','imo':'in my opinion','tbh':'to be honest',
            'smh':'shaking my head','lol':'laughing','lmao':'laughing',
            'stfu':'shut up','gtfo':'get out','af':'very','ngl':'not going to lie',
            'kys':'kill yourself','kms':'kill myself',
            # Masked/Leet-speak Offensive Words for High Recall/Accuracy
            'k1ll': 'kill', 'k!ll': 'kill', 'k*ll': 'kill', 'd!e': 'die', 'd*e': 'die',
            'l0ser': 'loser', 'a$$': 'ass', 'b!tch': 'bitch', 'b1tch': 'bitch',
            'sh!t': 'shit', 'wh0re': 'whore', 'stf*': 'stfu', 'fre@k': 'freak',
            'ret@rd': 'retard', 'f*ck': 'fuck', 'f**k': 'fuck', 'fck': 'fuck',
            'tr@sh': 'trash', 'p@thetic': 'pathetic', 'f@t': 'fat', 'ugl1': 'ugly',
            'id1ot': 'idiot', 'n1gger': 'nigger', 'n1gga': 'nigger', 'w0rthless': 'worthless'
        }

        self.emoji_pattern = re.compile(
            "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U000024C2-\U0001F251]+",
            flags=re.UNICODE
        )

    def preprocess(self, text, for_model=True):
        if not text or not isinstance(text, str):
            return ""
        text = html.unescape(re.sub(r'<[^>]+>', '', text))
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'www\.\S+', '', text)
        text = re.sub(r'@(\w+)', r'\1', text)
        text = re.sub(r'#(\w+)', r'\1', text)
        text = self.emoji_pattern.sub('', text)
        words = text.split()
        expanded_words = []
        for w in words:
            clean_w = w.lower().strip(string.punctuation)
            if clean_w in self.slang_map:
                prefix = re.match(r'^[' + re.escape(string.punctuation) + r']*', w).group(0)
                suffix = re.search(r'[' + re.escape(string.punctuation) + r']*$', w).group(0)
                expanded_words.append(prefix + self.slang_map[clean_w] + suffix)
            else:
                expanded_words.append(w)
        text = ' '.join(expanded_words)
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        if not for_model:
            text = text.translate(str.maketrans('', '', string.punctuation))
            try:
                tokens = word_tokenize(text)
            except:
                tokens = text.split()
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens if t not in self.stop_words]
            text = ' '.join(tokens)
        return text

    def preprocess_batch(self, texts, for_model=True):
        return [self.preprocess(t, for_model) for t in texts]
