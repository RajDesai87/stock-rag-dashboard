from retriever import NewsRetriever
import time

def run_tests():
    retriever = NewsRetriever()
    
    test_cases = [
        {"query": "Quarterly earnings revenue and profit guidance", "ticker": "AAPL", "top_k": 3},
        {"query": "Electric vehicle delivery targets and factory production", "ticker": "TSLA", "top_k": 3},
        {"query": "Cloud revenue growth and AI model integration", "ticker": "MSFT", "top_k": 3},
    ]
    
    print("\n" + "="*60)
    print("RUNNING RAG RETRIEVAL SANITY CHECKS")
    print("="*60)
    
    for case in test_cases:
        t0 = time.time()
        res = retriever.retrieve(case["query"], ticker=case.get("ticker"), top_k=case["top_k"])
        latency = (time.time() - t0) * 1000
        
        print(f"\nQuery: '{case['query']}' | Ticker Filter: {case.get('ticker')} | Latency: {latency:.2f}ms")
        if len(res) == 0:
            print("[WARNING] No articles returned!")
        else:
            for i, row in res.iterrows():
                print(f"  [{row['similarity_score']:.4f}] ({row['trading_date']}) {row['title'][:70]}...")

if __name__ == "__main__":
    run_tests()
