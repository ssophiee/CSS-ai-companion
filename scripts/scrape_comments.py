"""
Add comments to existing Reddit post CSV files
Reads post_id from CSV and fetches comments using PRAW
"""

import praw
import pandas as pd
import time
import re
from tqdm import tqdm
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input CSV file (your existing posts)
INPUT_CSV = '/Users/sofianikolenko/Downloads/ВКР/UNI SS25/CSS/project/CSS-ai-companion/reddit_data/scraped_data/collection_3/all_subreddits_historical.csv'

# Output CSV file (posts with comments added)
OUTPUT_CSV = '/Users/sofianikolenko/Downloads/ВКР/UNI SS25/CSS/project/CSS-ai-companion/reddit_data/scraped_data/collection_3/all_subreddits_historical_with_comments.csv'

# Settings
COMMENT_LIMIT = 50  # Top N comments per post
DELAY_BETWEEN_POSTS = 1.0  # seconds (Reddit rate limit: 60 req/min)
SKIP_EXISTING_COMMENTS = True  # Skip posts that already have comments
CHECKPOINT_EVERY = 1000  # Save progress every N posts


# ============================================================================
# TEXT CLEANING
# ============================================================================

def clean_text(text):
    """Anonymize usernames and remove links for privacy"""
    if not text or pd.isna(text):
        return ""
    
    text = str(text)
    text = re.sub(r"u/[A-Za-z0-9_-]+", "u/[USER]", text)
    text = re.sub(r"r/[A-Za-z0-9_-]+", "r/[SUB]", text)
    text = re.sub(r"http\S+", "[LINK]", text)
    text = re.sub(r"\n+", " ", text)
    text = text.replace("|", " ")
    return text.strip()


# ============================================================================
# COMMENT FETCHER
# ============================================================================

class CommentFetcher:
    
    def __init__(self, client_id, client_secret, user_agent):
        """Initialize Reddit API connection"""
        self.reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent
        )
        print("✓ Successfully connected to Reddit API")
        print(f"✓ Rate limit: {self.reddit.auth.limits}")
    
    def fetch_comments(self, post_id, limit=COMMENT_LIMIT):
        """
        Fetch comments for a given post ID
        
        Args:
            post_id: Reddit post ID (without 't3_' prefix)
            limit: Maximum number of comments to fetch
            
        Returns:
            List of comment text strings
        """
        comments = []
        
        try:
            submission = self.reddit.submission(id=post_id)
            submission.comments.replace_more(limit=0)  # Flatten comment tree
            
            # Get top-level comments sorted by score
            top_comments = sorted(
                submission.comments, 
                key=lambda x: x.score if hasattr(x, 'score') else 0, 
                reverse=True
            )
            
            for comment in top_comments[:limit]:
                if hasattr(comment, 'body') and isinstance(comment.body, str):
                    body = comment.body
                    # Skip deleted/removed comments
                    if body not in ['[deleted]', '[removed]']:
                        comments.append(clean_text(body))
                        
        except Exception as e:
            print(f"  ⚠️  Error fetching comments for {post_id}: {e}")
        
        return comments
    
    def add_comments_to_dataframe(self, df, skip_existing=True, output_path=None):
        """
        Add comments to existing posts DataFrame with checkpointing
        
        Args:
            df: DataFrame with 'post_id' column
            skip_existing: Skip posts that already have comments
            output_path: Path to save checkpoints
            
        Returns:
            DataFrame with added comment columns
        """
        # Ensure necessary columns exist
        if 'num_comments_collected' not in df.columns:
            df['num_comments_collected'] = 0
        if 'comments_text' not in df.columns:
            df['comments_text'] = ""
        
        # Determine which posts need comments
        if skip_existing:
            needs_comments = df['num_comments_collected'] == 0
            posts_to_process = df[needs_comments]
            print(f"\n📊 Found {len(posts_to_process)} posts without comments (out of {len(df)} total)")
        else:
            posts_to_process = df
            print(f"\n📊 Processing all {len(df)} posts")
        
        if len(posts_to_process) == 0:
            print("✓ All posts already have comments!")
            return df
        
        # Fetch comments with progress bar and checkpointing
        print("\n🔄 Fetching comments...")
        print(f"💾 Checkpointing every {CHECKPOINT_EVERY} posts")
        
        processed_count = 0
        for idx in tqdm(posts_to_process.index, desc="Fetching comments"):
            post_id = df.at[idx, 'post_id']
            
            # Fetch comments
            comments = self.fetch_comments(post_id, limit=COMMENT_LIMIT)
            
            # Update DataFrame
            df.at[idx, 'num_comments_collected'] = len(comments)
            df.at[idx, 'comments_text'] = " ||| ".join(comments) if comments else ""
            
            processed_count += 1
            
            # Checkpoint: save progress every N posts
            if output_path and processed_count % CHECKPOINT_EVERY == 0:
                df.to_csv(output_path, index=False, encoding='utf-8')
                print(f"\n💾 Checkpoint saved at {processed_count} posts")
            
            # Rate limiting
            time.sleep(DELAY_BETWEEN_POSTS)
        
        print(f"\n✅ Added comments to {len(posts_to_process)} posts")
        return df


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("="*70)
    print("Reddit Comment Fetcher for Existing Posts")
    print("="*70)
    
    # Load credentials
    CLIENT_ID = os.getenv('REDDIT_CLIENT_ID')
    CLIENT_SECRET = os.getenv('REDDIT_CLIENT_SECRET')
    USER_AGENT = os.getenv('REDDIT_USER_AGENT', 'academic_research:ai_companion_study:v1.0')
    
    if not CLIENT_ID or not CLIENT_SECRET:
        print("\n❌ Please set your Reddit API credentials in .env file!")
        return
    
    # Check if input file exists
    if not os.path.exists(INPUT_CSV):
        print(f"\n❌ Input file not found: {INPUT_CSV}")
        print("Please update INPUT_CSV path in the script")
        return
    
    # Load existing posts
    print(f"\n📂 Loading posts from: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)
    print(f"✓ Loaded {len(df)} posts")
    
    # Check for required columns
    if 'post_id' not in df.columns:
        print("\n❌ CSV must have 'post_id' column!")
        return
    
    # Initialize fetcher
    try:
        fetcher = CommentFetcher(CLIENT_ID, CLIENT_SECRET, USER_AGENT)
    except Exception as e:
        print(f"❌ Failed to connect: {e}")
        return
    
    # Fetch comments (with checkpointing)
    df_with_comments = fetcher.add_comments_to_dataframe(
        df, 
        skip_existing=SKIP_EXISTING_COMMENTS,
        output_path=OUTPUT_CSV  # Enable checkpointing
    )
    
    # Save updated CSV
    print(f"\n💾 Saving to: {OUTPUT_CSV}")
    df_with_comments.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print("✅ Done!")
    
    # Print summary
    total_comments = df_with_comments['num_comments_collected'].sum()
    avg_comments = df_with_comments['num_comments_collected'].mean()
    
    print(f"\n{'='*70}")
    print("📊 SUMMARY")
    print(f"{'='*70}")
    print(f"Total posts: {len(df_with_comments):,}")
    print(f"Total comments collected: {total_comments:,}")
    print(f"Average comments per post: {avg_comments:.1f}")
    print(f"Posts with comments: {(df_with_comments['num_comments_collected'] > 0).sum():,}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()