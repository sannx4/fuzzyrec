from googleapiclient.discovery import build
from dotenv import load_dotenv
import os

# Load .env
load_dotenv()

# Get key
API_KEY = os.getenv("YOUTUBE_API_KEY")

# Initialize API
youtube = build("youtube", "v3", developerKey=API_KEY)

# Fetch trending videos
req = youtube.videos().list(
    part="snippet,statistics",
    chart="mostPopular",
    regionCode="IN",
    maxResults=5
)
res = req.execute()

# Print results
print("\n🎥 Top Trending Videos in India:\n")
for item in res["items"]:
    title = item["snippet"]["title"]
    channel = item["snippet"]["channelTitle"]
    views = item["statistics"].get("viewCount", "0")
    print(f"▶ {title}\n   Channel: {channel}\n   Views: {views}\n")
