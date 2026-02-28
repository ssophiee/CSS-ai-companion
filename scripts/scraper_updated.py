"""
Reddit Historical Data Collector for AI Companion Research
Uses Arctic Shift API for historical data (2020-2025+)
Falls back to PRAW for recent data

Supports collecting posts AND comments from multiple subreddits across years
"""

import requests
import pandas as pd
import time
import re
from datetime import datetime, timedelta
import os
from tqdm import tqdm
from dotenv import load_dotenv

# Optional: PRAW for recent data (comment out if not needed)
try:
    import praw
    PRAW_AVAILABLE = True
except ImportError:
    PRAW_AVAILABLE = False
    print("⚠️  PRAW not installed. Using Arctic Shift API only.")

# Load environment variables
load_dotenv()


# ============================================================================
# CONFIGURATION
# ============================================================================

# Subreddits to collect from
SUBREDDITS_CONFIG = {
    'replika': {
        'limit_per_year': 25000,
        'years': range(2020, 2026)  # 2020-2025
    },
    'CharacterAI': {
        'limit_per_year': 25000,
        'years': range(2022, 2026)  # CharacterAI started ~2022
    },
    'MyBoyfriendIsAI': {
        'limit_per_year': 25000,
        'years': range(2020, 2026)
    },
    'MyGirlfriendIsAI': {
        'limit_per_year': 25000,
        'years': range(2020, 2026)
    },
    'AIRelationships': {
        'limit_per_year': 25000,
        'years': range(2020, 2026)
    }
}

# API Configuration
ARCTIC_SHIFT_BASE_URL = "https://arctic-shift.photon-reddit.com/api"
ARCTIC_SHIFT_LIMIT_PER_REQUEST = 100  # Max items per API call

# Collection settings
COMMENT_LIMIT = 50  # Top N comments per post
OUTPUT_DIR = '/Users/sofianikolenko/Downloads/ВКР/UNI SS25/CSS/project/CSS-ai-companion/reddit_data/scraped_data/collection_3'
DELAY_BETWEEN_REQUESTS = 1.0  # seconds (be respectful to the API)
DELAY_BETWEEN_SUBREDDITS = 10  # seconds


# ============================================================================
# TEXT CLEANING
# ============================================================================

def clean_text(text):
    """
    Anonymize usernames and remove links for privacy
    """
    if not text or pd.isna(text):
        return ""
    
    text = str(text)
    text = re.sub(r"u/[A-Za-z0-9_-]+", "u/[USER]", text)
    text = re.sub(r"r/[A-Za-z0-9_-]+", "r/[SUB]", text)
    text = re.sub(r"http\S+", "[LINK]", text)
    text = re.sub(r"\n+", " ", text)
    text = text.replace("|", " ")  # Avoid delimiter conflicts
    return text.strip()


# ============================================================================
# ARCTIC SHIFT API COLLECTOR
# ============================================================================

class ArcticShiftCollector:
    """
    Collector using Arctic Shift API for historical Reddit data
    """
    
    def __init__(self):
        self.base_url = ARCTIC_SHIFT_BASE_URL
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'AcademicResearch/1.0 (AI Companion Study)'
        })
        print("✓ Arctic Shift API collector initialized")
        self._test_connection()
    
    def _test_connection(self):
        """Test API connectivity"""
        try:
            response = self.session.get(f"{self.base_url}/posts/search", 
                                        params={'subreddit': 'test', 'limit': 1},
                                        timeout=10)
            if response.status_code == 200:
                print("✓ Successfully connected to Arctic Shift API")
            else:
                print(f"⚠️  API returned status {response.status_code}")
        except Exception as e:
            print(f"⚠️  Connection test failed: {e}")
    
    def fetch_posts_for_period(self, subreddit, start_date, end_date, limit=1000):
        """
        Fetch posts for a specific time period using pagination
        
        Args:
            subreddit: Subreddit name (without r/)
            start_date: Start date string 'YYYY-MM-DD'
            end_date: End date string 'YYYY-MM-DD'
            limit: Maximum posts to fetch
            
        Returns:
            List of post dictionaries
        """
        all_posts = []
        url = f"{self.base_url}/posts/search"
        
        # Pagination loop
        current_before = end_date
        
        while len(all_posts) < limit:
            params = {
                'subreddit': subreddit,
                'after': start_date,
                'before': current_before,
                'limit': min(ARCTIC_SHIFT_LIMIT_PER_REQUEST, limit - len(all_posts)),
                'sort': 'desc',
                'sort_type': 'created_utc'
            }
            
            try:
                response = self.session.get(url, params=params, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    posts = data.get('data', [])
                    
                    if not posts:
                        break  # No more posts
                    
                    all_posts.extend(posts)
                    
                    # Update pagination cursor to oldest post's date
                    oldest_timestamp = posts[-1].get('created_utc', 0)
                    if oldest_timestamp:
                        current_before = datetime.utcfromtimestamp(oldest_timestamp).strftime('%Y-%m-%d')
                    else:
                        break
                    
                    # Check rate limit headers
                    remaining = response.headers.get('X-RateLimit-Remaining')
                    if remaining and int(remaining) < 5:
                        print(f"    ⚠️  Rate limit low ({remaining}), waiting...")
                        time.sleep(5)
                    
                elif response.status_code == 429:
                    print(f"    ⚠️  Rate limited, waiting 60s...")
                    time.sleep(60)
                    continue
                else:
                    print(f"    ❌ API error: {response.status_code}")
                    break
                    
            except requests.exceptions.Timeout:
                print(f"    ⚠️  Timeout, retrying...")
                time.sleep(5)
                continue
            except Exception as e:
                print(f"    ❌ Error: {e}")
                break
            
            time.sleep(DELAY_BETWEEN_REQUESTS)
        
        return all_posts
    
    def fetch_comments_for_post(self, post_id, limit=COMMENT_LIMIT):
        """
        Fetch comments for a specific post
        
        Args:
            post_id: Reddit post ID
            limit: Maximum comments to fetch
            
        Returns:
            List of comment text strings
        """
        url = f"{self.base_url}/comments/search"
        comments = []
        
        params = {
            'link_id': f't3_{post_id}',
            'limit': limit,
            'sort': 'desc',
            'sort_type': 'score'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                for comment in data.get('data', []):
                    body = comment.get('body', '')
                    if body and body != '[deleted]' and body != '[removed]':
                        comments.append(clean_text(body))
        except Exception as e:
            pass  # Silently skip comment errors
        
        return comments[:limit]
    
    def collect_subreddit_historical(self, subreddit_name, years, limit_per_year=2000, 
                                      collect_comments=True):
        """
        Collect historical posts from a subreddit across multiple years
        
        Args:
            subreddit_name: Name of subreddit
            years: Iterable of years to collect (e.g., range(2020, 2026))
            limit_per_year: Max posts per year
            collect_comments: Whether to fetch comments for each post
            
        Returns:
            DataFrame of posts with comments
        """
        print(f"\n{'='*70}")
        print(f"📥 Collecting historical data from r/{subreddit_name}")
        print(f"   Years: {min(years)} - {max(years)}")
        print(f"{'='*70}")
        
        all_posts_data = []
        all_comments = []
        
        for year in years:
            start_date = f"{year}-01-01"
            end_date = f"{year}-12-31"
            
            print(f"\n  📅 Year {year}...")
            
            # Fetch posts for this year
            posts = self.fetch_posts_for_period(
                subreddit=subreddit_name,
                start_date=start_date,
                end_date=end_date,
                limit=limit_per_year
            )
            
            print(f"     Found {len(posts)} posts")
            
            # Process each post
            for post in tqdm(posts, desc=f"    Processing {year}", leave=False):
                # Skip stickied posts
                if post.get('stickied', False):
                    continue
                
                # Fetch comments if requested
                comments = []
                if collect_comments:
                    comments = self.fetch_comments_for_post(post.get('id', ''))
                    time.sleep(0.3)  # Small delay for comment fetching
                
                # Build post data
                title = post.get('title', '')
                selftext = post.get('selftext', '') or ''
                
                post_dict = {
                    'post_id': post.get('id', ''),
                    'subreddit': subreddit_name,
                    'title': clean_text(title),
                    'selftext': clean_text(selftext),
                    'full_text': clean_text(f"{title} {selftext}"),
                    'author': post.get('author', '[deleted]') or '[deleted]',
                    'created_utc': datetime.utcfromtimestamp(
                        post.get('created_utc', 0)
                    ).isoformat() if post.get('created_utc') else '',
                    'year': year,
                    'score': post.get('score', 0),
                    'upvote_ratio': post.get('upvote_ratio', 0),
                    'num_comments': post.get('num_comments', 0),
                    'url': post.get('url', ''),
                    'permalink': f"https://reddit.com{post.get('permalink', '')}",
                    'is_self': post.get('is_self', True),
                    'link_flair_text': post.get('link_flair_text', ''),
                    'num_comments_collected': len(comments),
                    'comments_text': " ||| ".join(comments) if comments else "",
                    'comments_list': comments
                }
                
                all_posts_data.append(post_dict)
                all_comments.extend(comments)
        
        print(f"\n✅ Collected {len(all_posts_data)} total posts with {len(all_comments)} comments")
        
        return pd.DataFrame(all_posts_data)
    
    def collect_full_dataset(self, subreddits_config, output_dir=OUTPUT_DIR):
        """
        Collect historical data from multiple subreddits
        
        Args:
            subreddits_config: Dictionary of subreddit configurations
            output_dir: Directory to save output files
            
        Returns:
            Combined DataFrame of all posts
        """
        os.makedirs(output_dir, exist_ok=True)
        
        all_dfs = []
        
        print(f"\n🚀 Starting historical data collection")
        print(f"   Subreddits: {len(subreddits_config)}")
        print(f"   Output: {output_dir}/")
        print(f"{'='*70}")
        
        for idx, (subreddit, config) in enumerate(subreddits_config.items(), 1):
            print(f"\n[{idx}/{len(subreddits_config)}] r/{subreddit}")
            
            # Collect data
            df = self.collect_subreddit_historical(
                subreddit_name=subreddit,
                years=config.get('years', range(2020, 2026)),
                limit_per_year=config.get('limit_per_year', 2000),
                collect_comments=config.get('collect_comments', True)
            )
            
            if len(df) > 0:
                # Save individual subreddit file
                filename = f"{output_dir}/{subreddit}_historical.csv"
                # Drop the list column for CSV (keep text version)
                df_save = df.drop(columns=['comments_list'], errors='ignore')
                df_save.to_csv(filename, index=False, encoding='utf-8')
                print(f"💾 Saved to {filename}")
                
                all_dfs.append(df)
            
            # Delay between subreddits
            if idx < len(subreddits_config):
                print(f"\n⏱️  Waiting {DELAY_BETWEEN_SUBREDDITS}s before next subreddit...")
                time.sleep(DELAY_BETWEEN_SUBREDDITS)
        
        # Combine all data
        if all_dfs:
            combined_df = pd.concat(all_dfs, ignore_index=True)
            
            # Save combined file
            combined_file = f"{output_dir}/all_subreddits_historical.csv"
            combined_save = combined_df.drop(columns=['comments_list'], errors='ignore')
            combined_save.to_csv(combined_file, index=False, encoding='utf-8')
            print(f"\n💾 Combined data saved to: {combined_file}")
            
            # Print summary
            self._print_summary(combined_df)
            
            return combined_df
        
        return pd.DataFrame()
    
    def _print_summary(self, df):
        """Print collection summary statistics"""
        print(f"\n{'='*70}")
        print("📊 COLLECTION SUMMARY")
        print(f"{'='*70}")
        
        print(f"\n📝 Total posts collected: {len(df):,}")
        
        print(f"\n📌 By subreddit:")
        print(df['subreddit'].value_counts().to_string())
        
        print(f"\n📅 By year:")
        print(df['year'].value_counts().sort_index().to_string())
        
        if 'created_utc' in df.columns:
            df['created_datetime'] = pd.to_datetime(df['created_utc'])
            print(f"\n📆 Date range:")
            print(f"   Earliest: {df['created_datetime'].min()}")
            print(f"   Latest: {df['created_datetime'].max()}")
        
        print(f"\n📈 Average metrics:")
        print(f"   Score: {df['score'].mean():.1f}")
        print(f"   Comments: {df['num_comments'].mean():.1f}")
        print(f"   Text length: {df['full_text'].str.len().mean():.0f} chars")
        
        total_comments = df['num_comments_collected'].sum()
        print(f"\n💬 Total comments collected: {total_comments:,}")
        
        print(f"\n{'='*70}")


# ============================================================================
# ALTERNATIVE: PRAW-BASED COLLECTOR (for very recent data)
# ============================================================================

class PRAWCollector:
    """
    Collector using PRAW for recent Reddit data
    Use this for data from the past few months that Arctic Shift might not have yet
    """
    
    def __init__(self, client_id, client_secret, user_agent):
        if not PRAW_AVAILABLE:
            raise ImportError("PRAW is not installed. Run: pip install praw")
        
        self.reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent
        )
        print("✓ PRAW collector initialized")
    
    # ... (Include original PRAW methods here if needed)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("="*70)
    print("Reddit Historical Data Collector")
    print("Using Arctic Shift API for multi-year data collection")
    print("="*70)
    
    # Initialize collector
    collector = ArcticShiftCollector()
    
    # Collect data
    df = collector.collect_full_dataset(SUBREDDITS_CONFIG, OUTPUT_DIR)
    
    print("\n✅ Data collection complete!")
    print(f"📁 Files saved in '{OUTPUT_DIR}/' directory")
    print(f"📊 Total posts collected: {len(df):,}")


if __name__ == "__main__":
    main()