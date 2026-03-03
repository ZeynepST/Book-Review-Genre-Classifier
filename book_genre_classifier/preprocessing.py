import gensim
from collections import defaultdict

genre_words = {
    'romance': ['romance','affair','affection','heart','passion'],
    'sci-fi': ['science fiction','space','science','alien','sci-fi'],
    'historical': ['history','historical','past','time','period','war'],
    'fantasy': ['wizard','fairy','magic','magical','fantasy','dragon'],
    'children': ['children','child','baby','kid','education','educational'],
    'thriller': ['thriller','suspense','tense','danger','unexpected','twist','hawking'],
    'adventure': ['journey','adventure','hero','voyage','expedition']
}

def tokenize_text(df, column='Review'):
    """Tokenizes and preprocesses text column"""
    df[column] = df[column].apply(lambda row: gensim.utils.simple_preprocess(str(row)))
    return df

def assign_genre(tokens, genre_dict=genre_words):
    """Assigns genre based on keyword counts"""
    counts = defaultdict(int)
    for genre, keywords in genre_dict.items():
        for kw in keywords:
            counts[genre] += tokens.count(kw)
    return max(counts, key=counts.get)