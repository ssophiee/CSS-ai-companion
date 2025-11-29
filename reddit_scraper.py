"""
Reddit Data Collector for AI Companion vs Human Relationship Research
Collects posts from multiple subreddits with proper rate limiting to avoid being blocked
"""

import praw
import pandas as pd
import time
from datetime import datetime
import os
from dotenv import load_dotenv
from subreddit_configs import SUBREDDITS_CONFIG_2  
# Load environment variables from .env file
load_dotenv()


class RedditDataCollector:
    def __init__(self, client_id, client_secret, user_agent):
        """Initialize Reddit API connection"""
        self.reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent
        )
        print("✓ Successfully connected to Reddit API")
        
    def collect_posts(self, subreddit_name, limit=1000, time_filter='year', sort_by='top'):
        """
        Collect posts from a subreddit with rate limiting
        
        Args:
            subreddit_name: Name of subreddit (without r/)
            limit: Maximum number of posts to collect
            time_filter: 'all', 'year', 'month', 'week', 'day'
            sort_by: 'hot', 'new', 'top', 'rising'
        """
        print(f"\n📥 Collecting from r/{subreddit_name}...")
        subreddit = self.reddit.subreddit(subreddit_name)
        posts_data = []
        
        try:
            # Get posts based on sort method
            if sort_by == 'top':
                posts = subreddit.top(time_filter=time_filter, limit=limit)
            elif sort_by == 'hot':
                posts = subreddit.hot(limit=limit)
            elif sort_by == 'new':
                posts = subreddit.new(limit=limit)
            else:
                posts = subreddit.rising(limit=limit)
            
            count = 0
            for post in posts:
                # Skip stickied/pinned posts
                if post.stickied:
                    continue
                
                post_dict = {
                    'post_id': post.id,
                    'subreddit': subreddit_name,
                    'title': post.title,
                    'selftext': post.selftext,
                    'author': str(post.author) if post.author else '[deleted]',
                    'created_utc': datetime.fromtimestamp(post.created_utc).isoformat(),
                    'score': post.score,
                    'upvote_ratio': post.upvote_ratio,
                    'num_comments': post.num_comments,
                    'url': post.url,
                    'permalink': f"https://reddit.com{post.permalink}",
                    'is_self': post.is_self,
                    'link_flair_text': post.link_flair_text
                }
                
                posts_data.append(post_dict)
                count += 1
                
                # Progress indicator every 50 posts
                if count % 50 == 0:
                    print(f"  Collected {count} posts...")
                    time.sleep(2)  # Longer pause every 50 posts
                
                # Small delay between each post (CRITICAL for avoiding blocks)
                time.sleep(0.1)
            
            print(f"✓ Successfully collected {len(posts_data)} posts from r/{subreddit_name}")
            
        except Exception as e:
            print(f"✗ Error collecting from r/{subreddit_name}: {e}")
        
        return posts_data
    
    def collect_full_dataset(self, subreddits_config, output_dir='reddit_data'):
        """Collect posts from multiple subreddits"""
        os.makedirs(output_dir, exist_ok=True)
        all_posts = []
        
        for subreddit, config in subreddits_config.items():
            print(f"\n{'='*60}")
            print(f"Processing r/{subreddit}")
            print(f"{'='*60}")
            
            posts = self.collect_posts(
                subreddit_name=subreddit,
                limit=config.get('limit', 1000),
                time_filter=config.get('time_filter', 'year'),
                sort_by=config.get('sort_by', 'top')
            )
            
            all_posts.extend(posts)
            
            # Save individual subreddit data as backup
            df_sub = pd.DataFrame(posts)
            filename = f"{output_dir}/{subreddit}_posts.csv"
            df_sub.to_csv(filename, index=False, encoding='utf-8')
            print(f"✓ Saved to {filename}")
            
            # CRITICAL: Longer pause between subreddits (10-15 seconds)
            print("⏱  Waiting 15 seconds before next subreddit...")
            time.sleep(15)
        
        # Combine all data
        df_all = pd.DataFrame(all_posts)
        combined_filename = f"{output_dir}/all_posts_combined.csv"
        df_all.to_csv(combined_filename, index=False, encoding='utf-8')
        
        print(f"\n✓ All data saved to {combined_filename}")
        print(f"📊 Total posts collected: {len(df_all)}")
        
        # Print summary statistics
        print("\n" + "="*60)
        print("📊 DATA COLLECTION SUMMARY")
        print("="*60)
        print(f"Total posts collected: {len(df_all)}")
        print("\nPosts per subreddit:")
        print(df_all['subreddit'].value_counts())
        print("\nDate range:")
        df_all['created_utc'] = pd.to_datetime(df_all['created_utc'])
        print(f"  Earliest: {df_all['created_utc'].min()}")
        print(f"  Latest: {df_all['created_utc'].max()}")
        
        return df_all


def main():
    """Main execution function"""
    print("="*60)
    print("Reddit Data Collector for Research Project")
    print("="*60)
    
    # Load credentials from environment variables
    CLIENT_ID = os.getenv('REDDIT_CLIENT_ID')
    CLIENT_SECRET = os.getenv('REDDIT_CLIENT_SECRET')
    USER_AGENT = os.getenv('REDDIT_USER_AGENT', 'academic_research:ai_companion_study:v1.0 (by /u/crab)')

    # Check if credentials are set
    if not CLIENT_ID or not CLIENT_SECRET:
        print("\n❌ Please set your Reddit API credentials in .env file!")
        print("\nSteps:")
        print("1. Create a .env file in the project root")
        print("2. Add the following variables:")
        print("   REDDIT_CLIENT_ID=your_client_id")
        print("   REDDIT_CLIENT_SECRET=your_client_secret")
        print("   REDDIT_USER_AGENT=your_user_agent (optional)")
        print("\n3. Get credentials from https://www.reddit.com/prefs/apps")
        return
    
    # Initialize collector
    try:
        collector = RedditDataCollector(CLIENT_ID, CLIENT_SECRET, USER_AGENT)
    except Exception as e:
        print(f"❌ Failed to connect: {e}")
        return
    
    # Configure subreddits to collect
    subreddits_config = SUBREDDITS_CONFIG_2
    
    print(f"\n🚀 Starting data collection...")
    print(f"📋 Collecting from {len(subreddits_config)} subreddits")
    print(f"⏱  Estimated time: ~{len(subreddits_config) * 5} minutes")
    
    df = collector.collect_full_dataset(subreddits_config)
    
    print("\n✅ Data collection complete!")
    print(f"📁 Files saved in 'reddit_data/' directory")


if __name__ == "__main__":
    main()