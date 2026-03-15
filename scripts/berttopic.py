"""
02_bertopic_temporal.py
=======================
BERTopic + LLM temporal topic modeling for the AI companion normalization study.

Designed to run on Google Colab with a T4 GPU.
Uses Llama 3.2 3B (via HuggingFace transformers) for generating meaningful topic labels.

Usage (Colab):
    1. Upload the project folder or mount Google Drive
    2. !pip install bertopic[all] sentence-transformers transformers torch accelerate nltk
    3. Run this script

Usage (local):
    python scripts/02_bertopic_temporal.py

Note on preprocessing:
    - Sentence-transformer embeddings use the cleaned (but not lemmatized) text
      because transformers capture semantic meaning best from natural language.
    - The CountVectorizer for c-TF-IDF uses a custom lemmatizing tokenizer
      (nltk WordNetLemmatizer + stopword removal) for cleaner topic keywords.
    - Both posts AND comments are combined into a single document per post.
"""

import os
import sys
import re
import logging
import warnings
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")


# ── Logging setup ──────────────────────────────────────────────────────────────
def setup_logger():
    """Configure logging to both file (logs/css/bertopic.log) and console."""
    log_dir = Path(__file__).resolve().parent.parent / "logs" / "css"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "bertopic.log"

    logger = logging.getLogger("bertopic")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # File handler
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)

    # Console handler (minimal format)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    logger.info("="*70)
    logger.info(f"BERTopic session started at {datetime.now().isoformat()}")
    logger.info(f"Log file: {log_file}")
    logger.info("="*70)
    return logger

log = setup_logger()

# Add parent dir so we can import the data loader
sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
data_loader = import_module("01_data_loader")

OUTPUT_DIR = data_loader.OUTPUT_DIR


# ── Custom lemmatizing tokenizer for c-TF-IDF ─────────────────────────────────
def _ensure_nltk_data():
    """Download required nltk data if not present."""
    import nltk
    for resource in ["wordnet", "omw-1.4", "stopwords", "averaged_perceptron_tagger_eng"]:
        try:
            nltk.data.find(f"corpora/{resource}" if resource != "averaged_perceptron_tagger_eng"
                           else f"taggers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def make_lemmatizing_tokenizer():
    """
    Create a tokenizer function that lemmatizes and removes stopwords.
    Used by CountVectorizer for c-TF-IDF topic keyword extraction.
    """
    _ensure_nltk_data()
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import stopwords
    from nltk import pos_tag

    lemmatizer = WordNetLemmatizer()

    # Expanded stopwords: standard English + Reddit/AI-specific noise words
    stop = set(stopwords.words("english"))
    stop.update([
        # Reddit noise
        "like", "just", "really", "would", "could", "also", "even", "much",
        "got", "get", "one", "thing", "things", "way", "going", "know",
        "think", "want", "make", "good", "time", "people", "say", "said",
        "yeah", "yes", "lol", "lmao", "lmfao", "omg", "smh",
        "edit", "update", "deleted", "removed", "post", "comment",
        "reddit", "subreddit", "sub", "op",
        # Very common verbs that add noise
        "use", "using", "used", "try", "trying", "tried",
        "see", "saw", "seen", "look", "looking", "looked",
        "feel", "feeling", "felt", "felt",
        "talk", "talking", "talked",
        "let", "still", "back", "right", "something", "someone",
        "anything", "nothing", "everything", "everyone", "well",
        "actually", "literally", "basically", "pretty", "maybe",
        "though", "since", "already", "always", "never",
        "gonna", "wanna", "gotta", "kinda", "sorta",
    ])

    # Map POS tags to WordNet POS
    def _get_wordnet_pos(treebank_tag):
        from nltk.corpus import wordnet
        if treebank_tag.startswith("J"):
            return wordnet.ADJ
        elif treebank_tag.startswith("V"):
            return wordnet.VERB
        elif treebank_tag.startswith("N"):
            return wordnet.NOUN
        elif treebank_tag.startswith("R"):
            return wordnet.ADV
        return wordnet.NOUN  # default

    def tokenize(text):
        # Simple word tokenization
        tokens = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
        # POS tag for better lemmatization
        tagged = pos_tag(tokens)
        # Lemmatize and filter stopwords
        result = []
        for word, tag in tagged:
            if word not in stop and len(word) > 2:
                lemma = lemmatizer.lemmatize(word, _get_wordnet_pos(tag))
                if lemma not in stop and len(lemma) > 2:
                    result.append(lemma)
        return result

    return tokenize


def build_bertopic_model(use_llm: bool = True, llm_model_name: str = "meta-llama/Llama-3.2-3B-Instruct",
                          num_docs: int = 100000):
    """
    Build and return a BERTopic model.

    Parameters
    ----------
    use_llm : bool
        If True, use an LLM (Llama 3.2 3B) for topic representation/naming.
        If False, use default c-TF-IDF keywords only.
    llm_model_name : str
        HuggingFace model ID for the LLM. Default: meta-llama/Llama-3.2-3B-Instruct
    num_docs : int
        Number of documents (used to adapt min_df and clustering params)
    """
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from bertopic.vectorizers import ClassTfidfTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP
    from hdbscan import HDBSCAN

    # ── Adaptive parameters based on dataset size ──────────────────────────
    min_cluster = max(10, min(50, num_docs // 50))
    min_samp = max(3, min(10, num_docs // 100))
    min_doc_freq = max(2, min(10, num_docs // 100))

    log.info(f"Adaptive params: min_cluster_size={min_cluster}, min_samples={min_samp}, min_df={min_doc_freq}")

    # ── Embedding model (uses raw cleaned text — no lemmatization) ──────────
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    # ── Dimensionality reduction ───────────────────────────────────────────
    umap_model = UMAP(
        n_neighbors=min(15, num_docs - 1),
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )

    # ── Clustering ─────────────────────────────────────────────────────────
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster,
        min_samples=min_samp,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    # ── Vectorizer with lemmatization (for c-TF-IDF topic keywords) ────────
    log.info("Building lemmatizing vectorizer ...")
    lemma_tokenizer = make_lemmatizing_tokenizer()

    vectorizer_model = CountVectorizer(
        tokenizer=lemma_tokenizer,
        ngram_range=(1, 2),
        min_df=min_doc_freq,
        max_df=0.95,
        max_features=10000,
    )

    ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)

    # ── Representation model (LLM or keyword-based) ────────────────────────
    representation_model = None
    if use_llm:
        try:
            import torch
            from transformers import pipeline
            from bertopic.representation import TextGeneration

            log.info(f"Loading LLM: {llm_model_name} ...")

            generator = pipeline(
                "text-generation",
                model=llm_model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                max_new_tokens=50,
                do_sample=False,
            )

            # Prompt template for topic naming
            prompt_template = """I have a topic that contains the following documents:
[DOCUMENTS]

The topic is described by the following keywords: [KEYWORDS]

Based on the above documents and keywords, give this topic a short, descriptive name (3-6 words).
Topic name:"""

            representation_model = TextGeneration(
                generator,
                prompt=prompt_template,
                doc_length=200,
                tokenizer="whitespace",
            )

            log.info("LLM loaded successfully!")

        except Exception as e:
            log.warning(f"Could not load LLM ({e}). Falling back to keyword-based names.")
            representation_model = None

    # ── Build BERTopic ─────────────────────────────────────────────────────
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        representation_model=representation_model,
        nr_topics="auto",
        top_n_words=10,
        verbose=True,
    )

    return topic_model


def run_topic_modeling(df: pd.DataFrame, use_llm: bool = True, sample_size: int = None):
    """
    Run BERTopic temporal topic modeling.

    Parameters
    ----------
    df : pd.DataFrame
        Output of data_loader.load_data()
    use_llm : bool
        Use LLM for topic naming
    sample_size : int or None
        If set, randomly sample this many documents (useful for testing on Colab)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ── Optionally sample ──────────────────────────────────────────────────
    if sample_size and len(df) > sample_size:
        log.info(f"Sampling {sample_size:,} documents from {len(df):,} ...")
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    docs = data_loader.get_documents_for_bertopic(df)
    timestamps = data_loader.get_timestamps_for_bertopic(df)

    log.info(f"Fitting BERTopic on {len(docs):,} documents ...")
    topic_model = build_bertopic_model(use_llm=use_llm, num_docs=len(docs))
    topics, probs = topic_model.fit_transform(docs)

    # ── Topic info ─────────────────────────────────────────────────────────
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(OUTPUT_DIR / "topic_info.csv", index=False)
    log.info(f"Found {len(topic_info) - 1} topics (excluding outlier topic -1)")
    log.info("Top 15 topics:")
    log.info("\n" + topic_info.head(16).to_string())

    # ── Topics over time ───────────────────────────────────────────────────
    log.info("Computing topics over time ...")
    topics_over_time = topic_model.topics_over_time(
        docs, timestamps, nr_bins=12,  # ~biannual bins across 2020-2025
    )
    topics_over_time.to_csv(OUTPUT_DIR / "topics_over_time.csv", index=False)

    # ── Per-subreddit topic distribution ───────────────────────────────────
    log.info("Computing per-subreddit topic distributions ...")
    df["topic"] = topics
    subreddit_topics = df.groupby(["subreddit", "topic"]).size().reset_index(name="count")
    subreddit_topics.to_csv(OUTPUT_DIR / "topics_by_subreddit.csv", index=False)

    # ── Per-year topic distribution ────────────────────────────────────────
    year_topics = df.groupby(["year", "topic"]).size().reset_index(name="count")
    year_topics.to_csv(OUTPUT_DIR / "topics_by_year.csv", index=False)

    # ── Assign topic labels to each document and save ──────────────────────
    topic_label_map = dict(zip(topic_info["Topic"], topic_info["Name"]))
    df["topic_name"] = df["topic"].map(topic_label_map)
    df[["post_id", "subreddit", "year", "topic", "topic_name", "combined_text"]].to_csv(
        OUTPUT_DIR / "documents_with_topics.csv", index=False
    )

    # ── Visualizations ─────────────────────────────────────────────────────
    log.info("Generating visualizations ...")

    # 1) Top topics bar chart
    fig, ax = plt.subplots(figsize=(14, 8))
    top_topics = topic_info[topic_info["Topic"] != -1].head(20)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(top_topics)))
    bars = ax.barh(range(len(top_topics)), top_topics["Count"], color=colors)
    ax.set_yticks(range(len(top_topics)))
    ax.set_yticklabels(top_topics["Name"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Documents", fontsize=12)
    ax.set_title("Top 20 Topics (BERTopic + LLM)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bertopic_top_topics.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 2) Topic evolution heatmap (year × top topics)
    top_n = 15
    top_topic_ids = topic_info[topic_info["Topic"] != -1].head(top_n)["Topic"].tolist()
    topic_names = {t: topic_info[topic_info["Topic"] == t]["Name"].values[0] for t in top_topic_ids}

    year_topic_pivot = year_topics[year_topics["topic"].isin(top_topic_ids)].pivot_table(
        index="topic", columns="year", values="count", fill_value=0
    )
    # Normalize per topic (row-wise) to show relative evolution
    year_topic_norm = year_topic_pivot.div(year_topic_pivot.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(12, 10))
    import matplotlib.colors as mcolors
    im = ax.imshow(year_topic_norm.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(year_topic_norm.columns)))
    ax.set_xticklabels(year_topic_norm.columns, fontsize=11)
    ax.set_yticks(range(len(year_topic_norm.index)))
    ax.set_yticklabels([topic_names.get(t, f"Topic {t}") for t in year_topic_norm.index], fontsize=9)
    ax.set_xlabel("Year", fontsize=12)
    ax.set_title("Topic Evolution Over Time (Normalized)", fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Relative Proportion", shrink=0.8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bertopic_temporal_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 3) Topics over time line chart (top 8 topics)
    top_8 = topic_info[topic_info["Topic"] != -1].head(8)["Topic"].tolist()
    fig, ax = plt.subplots(figsize=(14, 7))
    for tid in top_8:
        subset = topics_over_time[topics_over_time["Topic"] == tid]
        label = topic_names.get(tid, f"Topic {tid}")
        ax.plot(subset["Timestamp"], subset["Frequency"], marker="o", linewidth=2, label=label)
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Topic Trends Over Time (Top 8)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bertopic_topics_over_time.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 4) Topics by subreddit heatmap
    sub_pivot = subreddit_topics[subreddit_topics["topic"].isin(top_topic_ids)].pivot_table(
        index="topic", columns="subreddit", values="count", fill_value=0
    )
    sub_norm = sub_pivot.div(sub_pivot.sum(axis=0), axis=1)  # normalize per subreddit

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(sub_norm.values, cmap="PuBuGn", aspect="auto")
    ax.set_xticks(range(len(sub_norm.columns)))
    ax.set_xticklabels(sub_norm.columns, fontsize=10, rotation=30, ha="right")
    ax.set_yticks(range(len(sub_norm.index)))
    ax.set_yticklabels([topic_names.get(t, f"Topic {t}") for t in sub_norm.index], fontsize=9)
    ax.set_title("Topic Distribution by Subreddit (Normalized)", fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Relative Proportion", shrink=0.8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bertopic_topics_by_subreddit.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── Save model ─────────────────────────────────────────────────────────
    model_dir = OUTPUT_DIR / "topic_model"
    model_dir.mkdir(exist_ok=True)
    log.info(f"Saving BERTopic model to {model_dir} ...")
    topic_model.save(str(model_dir), serialization="safetensors", save_ctfidf=True, save_embedding_model="all-MiniLM-L6-v2")

    log.info(f"BERTopic analysis complete! Outputs saved to: {OUTPUT_DIR}")
    return topic_model, df


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BERTopic + LLM temporal topic modeling")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM, use keyword-based topic names only")
    parser.add_argument("--sample", type=int, default=None, help="Sample N documents (for quick testing)")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-3B-Instruct",
                        help="HuggingFace model ID for LLM topic naming")
    args = parser.parse_args()

    df = data_loader.load_data()
    run_topic_modeling(df, use_llm=not args.no_llm, sample_size=args.sample)