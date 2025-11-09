from googleapiclient.discovery import build
from dotenv import load_dotenv
import pandas as pd
import os
from datetime import datetime
from pathlib import Path

DATA_DIR = Path("data/queries")
DATA_DIR.mkdir(parents=True, exist_ok=True)

def fetch_youtube_videos(query="AI technology", max_results=10, region="IN"):
    """
    Fetch YouTube videos for a given query and save to a timestamped CSV.
    Used by Streamlit for search-based reel generation.
    """
    load_dotenv()
    API_KEY = os.getenv("YOUTUBE_API_KEY")
    if not API_KEY:
        raise ValueError("❌ Missing YOUTUBE_API_KEY in .env file")

    youtube = build("youtube", "v3", developerKey=API_KEY)

    # Fetch videos based on query
    req = youtube.search().list(
        q=query,
        part="snippet",
        type="video",
        maxResults=max_results,
        regionCode=region,
        relevanceLanguage="en",
    )
    res = req.execute()

    videos = []
    for item in res.get("items", []):
        vid_info = item.get("id", {})
        vid_id = vid_info.get("videoId")
        if not vid_id:
            # Skip non-video items
            continue

        snippet = item.get("snippet", {})
        videos.append({
            "query": query,
            "post_id": vid_id,
            "title": snippet.get("title", ""),
            "description": snippet.get("description", ""),
            "channel": snippet.get("channelTitle", ""),
            "hashtags": extract_hashtags(snippet.get("title", "") + " " + snippet.get("description", "")),
            "url": f"https://www.youtube.com/watch?v={vid_id}",
            "publish_time": snippet.get("publishedAt", ""),
        })

    df = pd.DataFrame(videos)

    # Save results to timestamped file
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = DATA_DIR / f"query_{query.replace(' ', '_')}_{ts}.csv"
    df.to_csv(out_path, index=False)

    print(f"[youtube_fetch] Saved {len(df)} videos for query '{query}' → {out_path}")
    return df

def extract_hashtags(text: str):
    """
    Extract hashtags from text. If none, returns an empty string.
    """
    words = text.split()
    tags = [w for w in words if w.startswith("#")]
    return ", ".join(tags) if tags else ""
    
if __name__ == "__main__":
    fetch_youtube_videos("AI technology", max_results=10)
