"""
Improved Keyword Analysis with TF-IDF and Better Filtering
This removes more meaningless words and finds distinctive keywords per category
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from wordcloud import WordCloud

# Download required NLTK resources
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

# ============================================================================
# LOAD DATA
# ============================================================================

df = pd.read_csv('reddit_data/all_posts_combined.csv')
print(f"Loaded {len(df)} posts")

# ============================================================================
# METHOD 1: ENHANCED STOP WORDS LIST
# ============================================================================

print("\n" + "="*70)
print("METHOD 1: Enhanced Stop Words Filtering")
print("="*70)

# Comprehensive stop words list
ENHANCED_STOP_WORDS = {
    # Original basic stop words
    'the', 'and', 'for', 'that', 'this', 'with', 'from', 'have', 
    'was', 'are', 'been', 'has', 'were', 'can', 'you', 'but', 
    'not', 'they', 'all', 'just', 'like', 'more', 'user', 'anon',
    'link', 'your', 'she', 'her', 'him', 'his', 'what', 'when',
    'would', 'could', 'should', 'there', 'their', 'about', 'into',
    'than', 'them', 'some', 'also', 'only', 'out', 'will', 'how',
    
    # Add more common words that don't add meaning
    'know', 'time', 'even', 'then', 'back', 'want', 'does', 'make',
    'really', 'think', 'because', 'things', 'other', 'said', 'told',
    'very', 'never', 'after', 'years', 'still', 'something', 'someone',
    'anyone', 'anything', 'being', 'doing', 'going', 'having', 'saying',
    'getting', 'feel', 'feels', 'feeling', 'felt', 'much', 'many',
    'most', 'both', 'each', 'every', 'ever', 'way', 'ways',
    'thing', 'people', 'person', 'life', 'myself', 'himself', 'herself',
    'itself', 'ourselves', 'themselves', 'here', 'well', 'where',
    'why', 'who', 'whom', 'which', 'while', 'during', 'before',
    'now', 'then', 'once', 'same', 'such', 'own', 'too',
    'dont', 'didnt', 'doesnt', 'cant', 'wont', 'isnt', 'arent',
    'hasnt', 'havent', 'hadnt', 'wasnt', 'werent', 'wouldnt',
    'couldnt', 'shouldnt', 'ive', 'youve', 'theyve', 'weve'
}


# ============================================================================
# LEMMATIZATION FUNCTION
# ============================================================================

def lemmatize_text(text):
    """
    Lemmatize text to reduce words to their base form
    Examples: 'feeling' -> 'feel', 'loved' -> 'love', 'relationships' -> 'relationship'
    """
    # Convert to lowercase
    text = text.lower()
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Lemmatize each token and filter
    lemmatized = []
    for token in tokens:
        # Only process alphabetic tokens of length >= 4
        if token.isalpha() and len(token) >= 4:
            lemma = lemmatizer.lemmatize(token, pos='v')  # verb
            if lemma == token:
                lemma = lemmatizer.lemmatize(token, pos='n')  # noun
            if lemma == token:
                lemma = lemmatizer.lemmatize(token, pos='a')  # adjective
            
            # Only keep if not in stop words
            if lemma not in ENHANCED_STOP_WORDS:
                lemmatized.append(lemma)
    
    return ' '.join(lemmatized)

print("\n" + "="*70)
print("Lemmatizing text (this may take a minute)...")
print("="*70)

# Create lemmatized versions of text
df['full_text_lemmatized'] = df['full_text'].fillna('').apply(lemmatize_text)

print("✓ Lemmatization complete!")

def get_top_words_enhanced(text_series, n=20, min_length=4):
    """Extract meaningful words with enhanced filtering"""
    text = ' '.join(text_series.fillna('').astype(str))
    text = text.lower()
    words = re.findall(r'\b[a-z]+\b', text)
    
    # Filter
    words = [w for w in words if len(w) >= min_length and w not in ENHANCED_STOP_WORDS]
    
    counter = Counter(words)
    return counter.most_common(n)

# Get top words from lemmatized text
ai_words_enhanced = get_top_words_enhanced(df[df['category'] == 'AI_companion']['full_text_lemmatized'], n=30)
human_words_enhanced = get_top_words_enhanced(df[df['category'] == 'human_relationship']['full_text_lemmatized'], n=30)

print("\nTop 30 words - AI Companion (Enhanced filtering + Lemmatization):")
for word, count in ai_words_enhanced:
    print(f"  {word}: {count}")

print("\nTop 30 words - Human Relationship (Enhanced filtering + Lemmatization):")
for word, count in human_words_enhanced:
    print(f"  {word}: {count}")

# ============================================================================
# METHOD 2: TF-IDF - DISTINCTIVE WORDS
# ============================================================================

print("\n" + "="*70)
print("METHOD 2: TF-IDF - Most Distinctive Words Per Category")
print("="*70)

# Prepare documents (one per category) - use lemmatized text
ai_text = ' '.join(df[df['category'] == 'AI_companion']['full_text_lemmatized'].fillna(''))
human_text = ' '.join(df[df['category'] == 'human_relationship']['full_text_lemmatized'].fillna(''))

documents = [ai_text, human_text]
labels = ['AI_companion', 'human_relationship']

# Create TF-IDF vectorizer with comprehensive stop words
english_stop_words = set(stopwords.words('english'))
all_stop_words = ENHANCED_STOP_WORDS.union(english_stop_words)

tfidf = TfidfVectorizer(
    max_features=100,
    stop_words=list(all_stop_words),
    min_df=1,
    ngram_range=(1, 1),  # unigrams only
    token_pattern=r'\b[a-z]{4,}\b'  # at least 4 letters
)

tfidf_matrix = tfidf.fit_transform(documents)
feature_names = tfidf.get_feature_names_out()

# Get top words by TF-IDF score for each category
def get_top_tfidf_words(tfidf_matrix, feature_names, doc_idx, n=20):
    """Get top n words by TF-IDF score for a document"""
    scores = tfidf_matrix[doc_idx].toarray().flatten()
    top_indices = scores.argsort()[-n:][::-1]
    return [(feature_names[i], scores[i]) for i in top_indices]

ai_tfidf_words = get_top_tfidf_words(tfidf_matrix, feature_names, 0, 30)
human_tfidf_words = get_top_tfidf_words(tfidf_matrix, feature_names, 1, 30)

print("\nTop 30 distinctive words - AI Companion (TF-IDF):")
for word, score in ai_tfidf_words:
    print(f"  {word}: {score:.4f}")

print("\nTop 30 distinctive words - Human Relationship (TF-IDF):")
for word, score in human_tfidf_words:
    print(f"  {word}: {score:.4f}")

# ============================================================================
# METHOD 3: UNIQUE/DISTINCTIVE WORDS (PRESENT IN ONE BUT NOT THE OTHER)
# ============================================================================

print("\n" + "="*70)
print("METHOD 3: Words Unique or Highly Distinctive to Each Category")
print("="*70)

def get_distinctive_words(cat1_series, cat2_series, n=20, min_freq=10):
    """Find words that appear much more in one category than another"""
    
    # Get word frequencies for each category
    cat1_text = ' '.join(cat1_series.fillna('').astype(str)).lower()
    cat2_text = ' '.join(cat2_series.fillna('').astype(str)).lower()
    
    cat1_words = [w for w in re.findall(r'\b[a-z]{4,}\b', cat1_text) 
                  if w not in ENHANCED_STOP_WORDS]
    cat2_words = [w for w in re.findall(r'\b[a-z]{4,}\b', cat2_text) 
                  if w not in ENHANCED_STOP_WORDS]
    
    cat1_counter = Counter(cat1_words)
    cat2_counter = Counter(cat2_words)
    
    # Calculate distinctiveness score (ratio of frequencies)
    distinctive = []
    for word in cat1_counter:
        if cat1_counter[word] >= min_freq:
            cat1_freq = cat1_counter[word]
            cat2_freq = cat2_counter.get(word, 1)  # avoid division by zero
            ratio = cat1_freq / cat2_freq
            distinctive.append((word, cat1_freq, cat2_freq, ratio))
    
    # Sort by ratio and frequency
    distinctive.sort(key=lambda x: (x[3], x[1]), reverse=True)
    return distinctive[:n]

ai_distinctive = get_distinctive_words(
    df[df['category'] == 'AI_companion']['full_text_lemmatized'],
    df[df['category'] == 'human_relationship']['full_text_lemmatized'],
    n=30,
    min_freq=20
)

human_distinctive = get_distinctive_words(
    df[df['category'] == 'human_relationship']['full_text_lemmatized'],
    df[df['category'] == 'AI_companion']['full_text_lemmatized'],
    n=30,
    min_freq=20
)

print("\nTop 30 distinctive words - AI Companion:")
print(f"{'Word':<20} {'AI Freq':<10} {'Human Freq':<12} {'Ratio':<10}")
print("-" * 52)
for word, ai_freq, human_freq, ratio in ai_distinctive:
    print(f"{word:<20} {ai_freq:<10} {human_freq:<12} {ratio:.2f}")

print("\nTop 30 distinctive words - Human Relationship:")
print(f"{'Word':<20} {'Human Freq':<12} {'AI Freq':<10} {'Ratio':<10}")
print("-" * 52)
for word, human_freq, ai_freq, ratio in human_distinctive:
    print(f"{word:<20} {human_freq:<12} {ai_freq:<10} {ratio:.2f}")

# ============================================================================
# VISUALIZATION: COMPARISON
# ============================================================================

print("\n" + "="*70)
print("Creating visualizations...")
print("="*70)

# Prepare data for visualization
fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 1. Enhanced stop words method
ai_df_enhanced = pd.DataFrame(ai_words_enhanced[:15], columns=['word', 'count'])
human_df_enhanced = pd.DataFrame(human_words_enhanced[:15], columns=['word', 'count'])

axes[0, 0].barh(ai_df_enhanced['word'], ai_df_enhanced['count'], color='#FF6B6B')
axes[0, 0].set_title('AI Companion: Enhanced Stop Words', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Frequency')
axes[0, 0].invert_yaxis()

axes[0, 1].barh(human_df_enhanced['word'], human_df_enhanced['count'], color='#4ECDC4')
axes[0, 1].set_title('Human Relationship: Enhanced Stop Words', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Frequency')
axes[0, 1].invert_yaxis()

# 2. TF-IDF method
ai_df_tfidf = pd.DataFrame(ai_tfidf_words[:15], columns=['word', 'score'])
human_df_tfidf = pd.DataFrame(human_tfidf_words[:15], columns=['word', 'score'])

axes[1, 0].barh(ai_df_tfidf['word'], ai_df_tfidf['score'], color='#FF6B6B')
axes[1, 0].set_title('AI Companion: TF-IDF Distinctive Words', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('TF-IDF Score')
axes[1, 0].invert_yaxis()

axes[1, 1].barh(human_df_tfidf['word'], human_df_tfidf['score'], color='#4ECDC4')
axes[1, 1].set_title('Human Relationship: TF-IDF Distinctive Words', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('TF-IDF Score')
axes[1, 1].invert_yaxis()

plt.tight_layout()
plt.savefig('reddit_data/improved_keywords_comparison.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: reddit_data/improved_keywords_comparison.png")

# ============================================================================
# BIGRAMS AND TRIGRAMS (PHRASES)
# ============================================================================

print("\n" + "="*70)
print("BONUS: Common Phrases (Bigrams)")
print("="*70)

def get_ngrams(text_series, n=2, top_k=20):
    """Extract top n-grams"""
    vectorizer = CountVectorizer(
        ngram_range=(n, n),
        stop_words=list(all_stop_words),
        max_features=top_k,
        token_pattern=r'\b[a-z]{3,}\b'
    )
    
    X = vectorizer.fit_transform(text_series.fillna(''))
    ngrams = vectorizer.get_feature_names_out()
    counts = X.sum(axis=0).A1
    
    ngram_counts = list(zip(ngrams, counts))
    ngram_counts.sort(key=lambda x: x[1], reverse=True)
    return ngram_counts

ai_bigrams = get_ngrams(df[df['category'] == 'AI_companion']['full_text_lemmatized'], n=2, top_k=20)
human_bigrams = get_ngrams(df[df['category'] == 'human_relationship']['full_text_lemmatized'], n=2, top_k=20)

print("\nTop 20 bigrams - AI Companion:")
for phrase, count in ai_bigrams:
    print(f"  {phrase}: {count}")

print("\nTop 20 bigrams - Human Relationship:")
for phrase, count in human_bigrams:
    print(f"  {phrase}: {count}")

# Visualize bigrams
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ai_bigrams_df = pd.DataFrame(ai_bigrams[:15], columns=['phrase', 'count'])
human_bigrams_df = pd.DataFrame(human_bigrams[:15], columns=['phrase', 'count'])

axes[0].barh(ai_bigrams_df['phrase'], ai_bigrams_df['count'], color='#FF6B6B')
axes[0].set_title('AI Companion: Top Bigrams', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Frequency')
axes[0].invert_yaxis()

axes[1].barh(human_bigrams_df['phrase'], human_bigrams_df['count'], color='#4ECDC4')
axes[1].set_title('Human Relationship: Top Bigrams', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Frequency')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('reddit_data/bigrams_comparison.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: reddit_data/bigrams_comparison.png")

# ============================================================================
# WORD CLOUDS
# ============================================================================

print("\n" + "="*70)
print("Creating Word Clouds...")
print("="*70)

# Prepare text for word clouds (using lemmatized text)
ai_text_clean = ' '.join(df[df['category'] == 'AI_companion']['full_text_lemmatized'].fillna(''))
human_text_clean = ' '.join(df[df['category'] == 'human_relationship']['full_text_lemmatized'].fillna(''))

# Create word clouds
fig, axes = plt.subplots(1, 2, figsize=(20, 10))

# AI Companion word cloud
wordcloud_ai = WordCloud(
    width=800,
    height=400,
    background_color='white',
    stopwords=all_stop_words,
    colormap='Reds',
    max_words=100,
    relative_scaling=0.5,
    min_font_size=10,
    regexp=r'\b[a-z]{4,}\b'  # at least 4 letters
).generate(ai_text_clean)

axes[0].imshow(wordcloud_ai, interpolation='bilinear')
axes[0].set_title('AI Companion Community - Word Cloud (Lemmatized)', fontsize=16, fontweight='bold', pad=20)
axes[0].axis('off')

# Human Relationship word cloud
wordcloud_human = WordCloud(
    width=800,
    height=400,
    background_color='white',
    stopwords=all_stop_words,
    colormap='Blues',
    max_words=100,
    relative_scaling=0.5,
    min_font_size=10,
    regexp=r'\b[a-z]{4,}\b'
).generate(human_text_clean)

axes[1].imshow(wordcloud_human, interpolation='bilinear')
axes[1].set_title('Human Relationship Community - Word Cloud (Lemmatized)', fontsize=16, fontweight='bold', pad=20)
axes[1].axis('off')

plt.tight_layout()
plt.savefig('reddit_data/wordclouds_comparison.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: reddit_data/wordclouds_comparison.png")

# ============================================================================
# TF-IDF WEIGHTED WORD CLOUDS (More sophisticated)
# ============================================================================

print("\nCreating TF-IDF weighted word clouds (distinctive words emphasized)...")

# Function to create word cloud from TF-IDF scores
def create_tfidf_wordcloud(tfidf_words, colormap='Reds'):
    """Create word cloud weighted by TF-IDF scores"""
    word_freq = {word: score for word, score in tfidf_words[:100]}
    
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white',
        colormap=colormap,
        relative_scaling=0.5,
        min_font_size=10
    ).generate_from_frequencies(word_freq)
    
    return wordcloud

# Create TF-IDF word clouds
fig, axes = plt.subplots(1, 2, figsize=(20, 10))

# Get more TF-IDF words for word clouds
ai_tfidf_words_full = get_top_tfidf_words(tfidf_matrix, feature_names, 0, 100)
human_tfidf_words_full = get_top_tfidf_words(tfidf_matrix, feature_names, 1, 100)

wordcloud_ai_tfidf = create_tfidf_wordcloud(ai_tfidf_words_full, 'Reds')
axes[0].imshow(wordcloud_ai_tfidf, interpolation='bilinear')
axes[0].set_title('AI Companion - TF-IDF Weighted Word Cloud (Lemmatized)\n(Distinctive words emphasized)', 
                  fontsize=16, fontweight='bold', pad=20)
axes[0].axis('off')

wordcloud_human_tfidf = create_tfidf_wordcloud(human_tfidf_words_full, 'Blues')
axes[1].imshow(wordcloud_human_tfidf, interpolation='bilinear')
axes[1].set_title('Human Relationship - TF-IDF Weighted Word Cloud (Lemmatized)\n(Distinctive words emphasized)', 
                  fontsize=16, fontweight='bold', pad=20)
axes[1].axis('off')

plt.tight_layout()
plt.savefig('reddit_data/wordclouds_tfidf.png', dpi=300, bbox_inches='tight')
print("✓ Saved: reddit_data/wordclouds_tfidf.png")

# ============================================================================
# STYLED WORD CLOUDS (Individual, larger)
# ============================================================================

print("\nCreating individual styled word clouds...")

# Individual AI word cloud
plt.figure(figsize=(16, 8))
wordcloud_ai_large = WordCloud(
    width=1600,
    height=800,
    background_color='white',
    stopwords=all_stop_words,
    colormap='Reds',
    max_words=150,
    relative_scaling=0.5,
    min_font_size=12,
    regexp=r'\b[a-z]{4,}\b',
    contour_width=2,
    contour_color='darkred'
).generate(ai_text_clean)

plt.imshow(wordcloud_ai_large, interpolation='bilinear')
plt.title('AI Companion Community - Word Cloud (Lemmatized)', fontsize=20, fontweight='bold', pad=20)
plt.axis('off')
plt.tight_layout()
plt.savefig('reddit_data/wordcloud_ai_large.png', dpi=300, bbox_inches='tight')
print("✓ Saved: reddit_data/wordcloud_ai_large.png")

# Individual Human word cloud
plt.figure(figsize=(16, 8))
wordcloud_human_large = WordCloud(
    width=1600,
    height=800,
    background_color='white',
    stopwords=all_stop_words,
    colormap='Blues',
    max_words=150,
    relative_scaling=0.5,
    min_font_size=12,
    regexp=r'\b[a-z]{4,}\b',
    contour_width=2,
    contour_color='darkblue'
).generate(human_text_clean)

plt.imshow(wordcloud_human_large, interpolation='bilinear')
plt.title('Human Relationship Community - Word Cloud (Lemmatized)', fontsize=20, fontweight='bold', pad=20)
plt.axis('off')
plt.tight_layout()
plt.savefig('reddit_data/wordcloud_human_large.png', dpi=300, bbox_inches='tight')
print("✓ Saved: reddit_data/wordcloud_human_large.png")

print("\n" + "="*70)
print("✅ IMPROVED KEYWORD ANALYSIS COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  📊 improved_keywords_comparison.png - 4-panel comparison")
print("  📊 bigrams_comparison.png - Common phrases")
print("  ☁️  wordclouds_comparison.png - Side-by-side word clouds")
print("  ☁️  wordclouds_tfidf.png - TF-IDF weighted word clouds")
print("  ☁️  wordcloud_ai_large.png - Large AI companion word cloud")
print("  ☁️  wordcloud_human_large.png - Large human relationship word cloud")
print("\nRecommendation: Use TF-IDF weighted word clouds for most distinctive words")
print("="*70)
