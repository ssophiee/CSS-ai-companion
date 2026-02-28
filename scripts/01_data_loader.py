"""
01_data_loader.py
=================
Shared data loading & preprocessing module for the AI companion normalization analysis.
Uses only collection_3 data.
"""

import os
import re
import pandas as pd
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "reddit_data" / "scraped_data" / "collection_3" / "all_subreddits_historical_with_comments.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# ── Text cleaning ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Thoroughly clean raw Reddit text for analysis.
    Handles: HTML entities, Reddit markdown, URLs, emojis, special chars,
    and normalizes whitespace and contractions.
    """
    if not isinstance(text, str) or text.strip() in ("[deleted]", "[removed]", ""):
        return ""

    # 1. Decode HTML entities
    import html
    text = html.unescape(text)

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\[LINK\]", "", text)

    # 3. Remove Reddit markdown formatting (keep the text content)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)   # [link text](url) → link text
    text = re.sub(r"!\[([^\]]*)\]\([^\)]+\)", "", text)      # ![alt](img) → remove
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)           # **bold** → bold
    text = re.sub(r"__([^_]+)__", r"\1", text)               # __bold__ → bold
    text = re.sub(r"\*([^*]+)\*", r"\1", text)               # *italic* → italic
    text = re.sub(r"_([^_]+)_", r"\1", text)                 # _italic_ → italic
    text = re.sub(r"~~([^~]+)~~", r"\1", text)               # ~~strike~~ → strike
    text = re.sub(r"^>+\s*", "", text, flags=re.MULTILINE)   # > blockquotes
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)  # # headers
    text = re.sub(r"`{1,3}[^`]*`{1,3}", "", text)           # `code` and ```code blocks```
    text = re.sub(r"^[\-\*]{3,}$", "", text, flags=re.MULTILINE)  # --- or *** dividers
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)

    # 4. Normalize common contractions (for regex matching)
    text = re.sub(r"i'm", "i'm", text, flags=re.IGNORECASE)
    text = re.sub(r"i've", "i've", text, flags=re.IGNORECASE)
    text = re.sub(r"don't", "don't", text, flags=re.IGNORECASE)
    text = re.sub(r"can't", "can't", text, flags=re.IGNORECASE)
    text = re.sub(r"won't", "won't", text, flags=re.IGNORECASE)
    text = re.sub(r"doesn't", "doesn't", text, flags=re.IGNORECASE)
    text = re.sub(r"isn't", "isn't", text, flags=re.IGNORECASE)
    text = re.sub(r"wasn't", "wasn't", text, flags=re.IGNORECASE)
    # Also handle unicode right single quotation mark (')
    text = text.replace("\u2019", "'")
    text = text.replace("\u2018", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')

    # 5. Remove emojis and special unicode (keep basic punctuation and letters)
    text = re.sub(
        r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
        r"\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U000024C2-\U0001F251"
        r"\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
        r"\U00002600-\U000026FF\U0000FE00-\U0000FE0F]+",
        " ", text
    )

    # 6. Remove remaining special characters but keep apostrophes and basic punctuation
    text = re.sub(r"[^\w\s'\".,!?;:\-/()\[\]&]", " ", text)

    # 7. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ── Main loader ────────────────────────────────────────────────────────────────
def load_data(verbose: bool = True) -> pd.DataFrame:
    """
    Load and preprocess the collection_3 dataset.

    Returns a DataFrame with columns:
        post_id, subreddit, title, selftext, full_text, author,
        created_utc (datetime), year (int), score, upvote_ratio,
        num_comments, comments_text,
        clean_post_text, clean_comments, combined_text
    """
    if verbose:
        print(f"Loading data from {DATA_FILE} ...")

    df = pd.read_csv(DATA_FILE, low_memory=False)

    # Parse datetime
    df["created_utc"] = pd.to_datetime(df["created_utc"], errors="coerce")
    df["year"] = df["year"].astype(int)

    # Clean texts
    df["clean_post_text"] = df["full_text"].apply(clean_text)
    df["clean_comments"] = df["comments_text"].apply(clean_text)

    # Combined text: post text + separator + comments
    df["combined_text"] = df.apply(
        lambda r: (r["clean_post_text"] + " ||| " + r["clean_comments"]).strip(" ||| "),
        axis=1,
    )

    # Drop rows where there is no usable text at all
    df = df[df["combined_text"].str.len() > 10].reset_index(drop=True)

    if verbose:
        print(f"  Loaded {len(df):,} posts")
        print(f"  Subreddits: {sorted(df['subreddit'].unique())}")
        print(f"  Years: {sorted(df['year'].unique())}")
        print(f"  Posts per year:\n{df['year'].value_counts().sort_index().to_string()}")

    return df


# ── Convenience helpers ────────────────────────────────────────────────────────
def get_documents_for_bertopic(df: pd.DataFrame) -> list[str]:
    """Return list of combined_text strings for BERTopic."""
    return df["combined_text"].tolist()


def get_timestamps_for_bertopic(df: pd.DataFrame) -> list:
    """Return list of timestamps (as datetime) aligned with documents."""
    return df["created_utc"].tolist()


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    print("\nSample row:")
    print(df[["subreddit", "year", "clean_post_text", "clean_comments"]].iloc[0])
    print(f"\nDataset shape: {df.shape}")
    print(f"Output directory: {OUTPUT_DIR}")
