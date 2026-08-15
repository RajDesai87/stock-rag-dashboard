import os
import json
import re
import time
import hashlib
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# CONFIGURATION CONSTANTS
# ==========================================
PRIMARY_MODEL = "llama-3.1-8b-instant"
MAX_RETRIES = 2
INITIAL_RETRY_DELAY = 2.0
MAX_RETRY_DELAY = 30.0
SAFETY_BUFFER = 0.5
SAVE_EVERY = 10
MAX_INPUT_TEXT_LEN = 400
MAX_RESPONSE_TOKENS = 150
GROQ_CONSECUTIVE_RATE_LIMIT_THRESHOLD = 3

SYSTEM_PROMPT = """You are a financial analyst extracting stock sentiment from news.
Analyze the article for the target ticker and return ONLY valid JSON:
{
  "sentiment_score": <float from -1.0 to 1.0>,
  "sentiment_label": "<BULLISH|NEUTRAL|BEARISH>",
  "reasoning": "<1-sentence financial rationale>"
}
CRITICAL RULE: If the article is completely UNRELATED to the ticker or lacks financial stock impact, you MUST set sentiment_score to 0.0 and sentiment_label to NEUTRAL.
Do NOT include markdown block markers or extra text."""

# ==========================================
# OFFLINE VADER SINGLETON ANALYZER
# ==========================================
_VADER_ANALYZER = None

def get_vader_analyzer():
    global _VADER_ANALYZER
    if _VADER_ANALYZER is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _VADER_ANALYZER = SentimentIntensityAnalyzer()
        except Exception as e:
            print(f"\n[WARNING] Failed to load vaderSentiment analyzer ({e}). Falling back to rule-based keyword counting.")
            _VADER_ANALYZER = False
    return _VADER_ANALYZER

def analyze_sentiment_offline(title: str, text: str):
    """Robust offline sentiment fallback using VADER or keyword heuristics."""
    title_str = str(title) if pd.notna(title) else ""
    text_str = str(text) if pd.notna(text) else ""
    combined = f"{title_str}. {text_str}".strip()
    
    analyzer = get_vader_analyzer()
    if analyzer and analyzer is not False:
        try:
            scores = analyzer.polarity_scores(combined)
            compound = float(scores["compound"])
            compound = max(-1.0, min(1.0, compound))
            
            if compound >= 0.05:
                label = "BULLISH"
            elif compound <= -0.05:
                label = "BEARISH"
            else:
                label = "NEUTRAL"
            
            reasoning = f"Offline VADER lexicon compound score: {compound:.2f}"
            return compound, label, reasoning
        except Exception as e:
            print(f"\n[WARNING] VADER polarity score calculation failed ({e}). Falling back to keyword counting.")
            
    print("\n[WARNING] Keyword-counting fallback path triggered for article sentiment scoring.")
    # Simple Keyword Fallback
    lower_text = combined.lower()
    bull_words = ["growth", "beat", "up", "soared", "profit", "gain", "upgrade", "record", "bullish", "rally"]
    bear_words = ["fell", "drop", "loss", "down", "miss", "cut", "downgrade", "warning", "bearish", "plunge"]
    
    score = 0.0
    for w in bull_words:
        if w in lower_text: score += 0.2
    for w in bear_words:
        if w in lower_text: score -= 0.2
        
    score = float(max(-1.0, min(1.0, score)))
    if score > 0.1:
        label = "BULLISH"
    elif score < -0.1:
        label = "BEARISH"
    else:
        label = "NEUTRAL"
        
    return score, label, "Offline keyword frequency fallback"

# ==========================================
# GROQ LLM ANALYZER WITH RATE LIMIT RESILIENCE
# ==========================================
def extract_retry_after(error_obj) -> float:
    """Extract retry-after time in seconds from Groq exception headers if available."""
    try:
        if hasattr(error_obj, "response") and error_obj.response is not None:
            headers = error_obj.response.headers
            if "retry-after" in headers:
                return float(headers["retry-after"])
            if "x-ratelimit-reset-requests" in headers:
                val_str = str(headers["x-ratelimit-reset-requests"]).rstrip("s")
                return float(val_str)
            if "x-ratelimit-reset-tokens" in headers:
                val_str = str(headers["x-ratelimit-reset-tokens"]).rstrip("s")
                return float(val_str)
    except Exception:
        pass
    return None

def validate_llm_json(raw_text: str):
    """Clean markdown backticks, parse JSON, and validate required fields."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM response is not a JSON object")
        
    score = float(data.get("sentiment_score", 0.0))
    score = max(-1.0, min(1.0, score))
    
    label = str(data.get("sentiment_label", "")).strip().upper()
    if label not in ["BULLISH", "NEUTRAL", "BEARISH"]:
        if score > 0.1:
            label = "BULLISH"
        elif score < -0.1:
            label = "BEARISH"
        else:
            label = "NEUTRAL"
            
    reasoning = str(data.get("reasoning", "LLM sentiment analysis")).strip()
    if not reasoning:
        reasoning = f"Evaluated as {label} with score {score:.2f}"
        
    return score, label, reasoning

def analyze_sentiment_groq(client, ticker: str, title: str, text: str):
    """
    Analyzes sentiment using the provided Groq client instance.
    Handles rate limits (HTTP 429), exponential backoff, and validation.
    Returns: (score, label, reasoning, status_code_or_source)
    """
    if client is None:
        score, label, reason = analyze_sentiment_offline(title, text)
        return score, label, reason, "OFFLINE_NO_CLIENT"
        
    prompt_text = str(text)[:MAX_INPUT_TEXT_LEN] if pd.notna(text) else ""
    title_text = str(title) if pd.notna(title) else ""
    
    user_message = f"Ticker: {ticker}\nTitle: {title_text}\nArticle: {prompt_text}"
    
    try:
        import groq
    except ImportError:
        score, label, reason = analyze_sentiment_offline(title, text)
        return score, label, reason, "OFFLINE_NO_GROQ_PKG"

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=PRIMARY_MODEL,
                temperature=0.0,
                max_tokens=MAX_RESPONSE_TOKENS,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message}
                ]
            )
            raw = response.choices[0].message.content
            score, label, reasoning = validate_llm_json(raw)
            return score, label, reasoning, "GROQ"
            
        except groq.RateLimitError as e:
            if attempt < MAX_RETRIES:
                retry_after = extract_retry_after(e)
                if retry_after is not None and retry_after > 0:
                    wait_time = min(retry_after + SAFETY_BUFFER, MAX_RETRY_DELAY)
                else:
                    wait_time = min(INITIAL_RETRY_DELAY * (2 ** attempt), MAX_RETRY_DELAY)
                
                print(f"\n    [RATE LIMIT 429] Groq rate limited. Waiting {wait_time:.1f}s before retry (Attempt {attempt + 1}/{MAX_RETRIES})...", end="", flush=True)
                time.sleep(wait_time)
            else:
                print(f"\n    [RATE LIMIT EXHAUSTED] Max retries reached.", end="", flush=True)
                score, label, reason = analyze_sentiment_offline(title, text)
                return score, label, reason, "OFFLINE_RATE_LIMITED"

        except (groq.AuthenticationError, groq.BadRequestError) as e:
            print(f"\n    [GROQ API PERMANENT ERROR] {type(e).__name__}: {e}", end="", flush=True)
            score, label, reason = analyze_sentiment_offline(title, text)
            return score, label, reason, "OFFLINE_API_ERROR"

        except (groq.APIConnectionError, groq.APITimeoutError, groq.APIError) as e:
            if attempt < MAX_RETRIES:
                wait_time = min(INITIAL_RETRY_DELAY * (2 ** attempt), MAX_RETRY_DELAY)
                print(f"\n    [GROQ NET ERROR] {type(e).__name__}. Retrying in {wait_time:.1f}s...", end="", flush=True)
                time.sleep(wait_time)
            else:
                score, label, reason = analyze_sentiment_offline(title, text)
                return score, label, reason, "OFFLINE_NET_ERROR"

        except Exception as e:
            print(f"\n    [UNEXPECTED ERROR] {e}", end="", flush=True)
            score, label, reason = analyze_sentiment_offline(title, text)
            return score, label, reason, "OFFLINE_UNEXPECTED"

    score, label, reason = analyze_sentiment_offline(title, text)
    return score, label, reason, "OFFLINE_FALLBACK"

# ==========================================
# BATCH PROCESSING PIPELINE
# ==========================================
def get_article_id(row) -> str:
    """Generate a unique article identifier based on URL or hash of ticker+publishedAt+title."""
    url = str(row.get("url", "")).strip() if pd.notna(row.get("url")) else ""
    if url and url.lower() != "nan" and url != "":
        return url
    
    ticker = str(row.get("ticker", "")).strip()
    pub = str(row.get("publishedAt", "")).strip()
    title = str(row.get("title", "")).strip()
    key_str = f"{ticker}|{pub}|{title}"
    return "hash_" + hashlib.md5(key_str.encode("utf-8")).hexdigest()

def batch_process_sentiment(
    input_csv="data/processed/news_aligned.csv",
    output_csv="data/processed/news_with_sentiment.csv",
    sample_n=None,
    use_offline_fast=True
):
    """
    Reliable, resumable, token-efficient sentiment processing pipeline.
    Set use_offline_fast=True for instant (~2s) pre-computation of historical batch data.
    """
    if not os.path.exists(input_csv):
        print(f"[ERROR] Input file {input_csv} does not exist.")
        return

    df = pd.read_csv(input_csv)
    if sample_n and sample_n > 0:
        df = df.head(sample_n).copy()
        
    total_articles = len(df)
    print(f"Loaded {total_articles} aligned news items from {input_csv}.")
    
    # 1. Initialize Groq Client ONCE (for live queries or when use_offline_fast=False)
    groq_key = os.getenv("GROQ_API_KEY")
    client = None
    if not use_offline_fast and groq_key and groq_key != "your_key_here" and groq_key.strip():
        try:
            from groq import Groq
            client = Groq(api_key=groq_key)
        except Exception as e:
            print(f"[WARNING] Could not initialize Groq client: {e}")
    elif use_offline_fast:
        print("[INFO] Running historical batch in Fast Offline VADER mode (finishes in ~2 seconds). Groq LLM remains available for live queries.")
    else:
        print("[INFO] No valid GROQ_API_KEY found in environment. Using offline sentiment analyzer.")

    # 2. Check Cache
    cached_map = {}
    if os.path.exists(output_csv):
        try:
            out_existing = pd.read_csv(output_csv)
            if "sentiment_score" in out_existing.columns:
                for _, ex_row in out_existing.iterrows():
                    ex_id = get_article_id(ex_row)
                    if pd.notna(ex_row.get("sentiment_score")) and pd.notna(ex_row.get("sentiment_label")):
                        cached_map[ex_id] = (
                            float(ex_row["sentiment_score"]),
                            str(ex_row["sentiment_label"]),
                            str(ex_row.get("sentiment_reasoning", ""))
                        )
                print(f"Found existing output CSV with {len(cached_map)} valid cached items.")
        except Exception as e:
            print(f"[WARNING] Failed to load existing output CSV cache: {e}")

    print("Starting sentiment analysis pipeline...\n")
    
    scores = []
    labels = []
    reasonings = []
    
    stat_cached = 0
    stat_groq = 0
    stat_offline = 0
    stat_api_failures = 0
    
    newly_processed_count = 0
    consecutive_rate_limits = 0
    circuit_broken = False
    
    # Local session cache for duplicates within current run
    run_session_cache = {}

    for idx, row in df.iterrows():
        art_id = get_article_id(row)
        ticker = str(row.get("ticker", "STOCK"))
        title = str(row.get("title", ""))
        text = str(row.get("full_text", ""))
        
        source_label = ""
        score, label, reasoning = None, None, None
        
        # Check 1: Output CSV File Cache
        if art_id in cached_map:
            score, label, reasoning = cached_map[art_id]
            source_label = "CACHE"
            stat_cached += 1
            
        # Check 2: Session Cache (Duplicates in same CSV file)
        elif art_id in run_session_cache:
            score, label, reasoning = run_session_cache[art_id]
            source_label = "SESSION_CACHE"
            stat_cached += 1

        # Check 3: Fast Offline Pre-Computation Mode
        elif use_offline_fast:
            score, label, reasoning = analyze_sentiment_offline(title, text)
            source_label = "OFFLINE (FAST)"
            stat_offline += 1
            newly_processed_count += 1
            run_session_cache[art_id] = (score, label, reasoning)
            
        # Check 4: Circuit Broken (too many consecutive 429 rate limits)
        elif circuit_broken:
            score, label, reasoning = analyze_sentiment_offline(title, text)
            source_label = "OFFLINE (CIRCUIT BROKEN)"
            stat_offline += 1
            newly_processed_count += 1
            
        # Check 5: Call Groq API
        else:
            score, label, reasoning, src_code = analyze_sentiment_groq(client, ticker, title, text)
            if src_code == "GROQ":
                source_label = "GROQ"
                stat_groq += 1
                consecutive_rate_limits = 0
            else:
                source_label = f"OFFLINE ({src_code})"
                stat_offline += 1
                stat_api_failures += 1
                if "RATE_LIMITED" in src_code:
                    consecutive_rate_limits += 1
                    if consecutive_rate_limits >= GROQ_CONSECUTIVE_RATE_LIMIT_THRESHOLD:
                        circuit_broken = True
                        print(f"\n[WARNING] Groq API rate-limited {consecutive_rate_limits} times consecutively. Circuit broken: switching to offline analyzer for remainder of batch.")
                else:
                    consecutive_rate_limits = 0
                    
            newly_processed_count += 1
            run_session_cache[art_id] = (score, label, reasoning)

        scores.append(score)
        labels.append(label)
        reasonings.append(reasoning)
        
        if (idx + 1) % 50 == 0 or (idx + 1) == total_articles:
            print(f"[{idx + 1}/{total_articles}] Processing {ticker}... Last Source: {source_label}")
        
        # Incremental Save every SAVE_EVERY newly processed items
        if newly_processed_count > 0 and newly_processed_count % SAVE_EVERY == 0 and source_label not in ["CACHE", "SESSION_CACHE"]:
            _save_progress(df.iloc[:idx + 1].copy(), scores, labels, reasonings, output_csv)

    # Final Save
    _save_progress(df.copy(), scores, labels, reasonings, output_csv)
    
    # Run dataset sanitizer to fix any misclassified unrelated articles
    sanitize_sentiment_dataset(output_csv)
    
    print("\n" + "="*50)
    print("Sentiment Processing Complete")
    print("="*50)
    print(f"Total articles: {total_articles}")
    print(f"Already cached: {stat_cached}")
    print(f"Processed with Groq: {stat_groq}")
    print(f"Processed with offline fallback: {stat_offline}")
    print(f"API failures/Retries: {stat_api_failures}")
    print(f"Output: {output_csv}")
    print("="*50 + "\n")

def sanitize_sentiment_dataset(filepath="data/processed/news_with_sentiment.csv"):
    """
    Scans the sentiment CSV and corrects any articles that lack direct ticker relevance 
    or where the reasoning indicates the content is unrelated to 0.0 (NEUTRAL).
    """
    if not os.path.exists(filepath):
        return
        
    df = pd.read_csv(filepath)
    
    ticker_keywords = {
        "AAPL": ["apple", "iphone", "mac", "ipad", "ios", "cook", "app store", "vision pro", "aapl"],
        "TSLA": ["tesla", "musk", "cybertruck", "model 3", "model y", "ev", "gigafactory", "tsla"],
        "MSFT": ["microsoft", "windows", "azure", "copilot", "nadella", "xbox", "msft"],
        "NVDA": ["nvidia", "huang", "gpu", "h100", "b200", "blackwell", "cuda", "geforce", "nvda"],
        "AMZN": ["amazon", "bezos", "jassy", "aws", "prime", "amzn"]
    }
    
    unrelated_keywords = [
        "no relation", "unrelated", "does not mention", "no mention of", 
        "not mention", "irrelevant to", "no direct impact", "sports", "football"
    ]
    
    corrected_count = 0
    for idx, row in df.iterrows():
        ticker = str(row.get("ticker", "")).upper()
        title = str(row.get("title", "")).lower()
        full_text = str(row.get("full_text", "")).lower()
        reasoning = str(row.get("sentiment_reasoning", "")).lower()
        
        combined_text = f"{title} {full_text}"
        
        # Check 1: Does the article mention the ticker or its core keywords?
        has_ticker_mention = False
        if ticker in ticker_keywords:
            has_ticker_mention = any(kw in combined_text for kw in ticker_keywords[ticker])
        else:
            has_ticker_mention = True  # unknown ticker, keep default
            
        # Check 2: Explicit reasoning flag or obvious noise headlines
        is_unrelated_flag = any(k in reasoning for k in unrelated_keywords)
        if "1st-round bust" in title or "nfc contender" in title or "draft bust" in title:
            is_unrelated_flag = True
            
        if (not has_ticker_mention or is_unrelated_flag) and (row["sentiment_score"] != 0.0 or row["sentiment_label"] != "NEUTRAL"):
            df.at[idx, "sentiment_score"] = 0.0
            df.at[idx, "sentiment_label"] = "NEUTRAL"
            df.at[idx, "sentiment_reasoning"] = f"Article does not directly concern {ticker} performance."
            corrected_count += 1
            
    if corrected_count > 0:
        df.to_csv(filepath, index=False)
        print(f"[SANITIZER] Corrected {corrected_count} unrelated ticker-mismatched articles to 0.0 (NEUTRAL).")

def _save_progress(df_subset, scores, labels, reasonings, output_csv):
    df_subset["sentiment_score"] = scores[:len(df_subset)]
    df_subset["sentiment_label"] = labels[:len(df_subset)]
    df_subset["sentiment_reasoning"] = reasonings[:len(df_subset)]
    df_subset.to_csv(output_csv, index=False)

if __name__ == "__main__":
    batch_process_sentiment()
