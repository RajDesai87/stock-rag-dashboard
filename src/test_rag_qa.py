from rag_qa import RAGQueryEngine
import time

def test_rag_queries():
    engine = RAGQueryEngine()
    
    test_queries = [
        {"query": "What is driving Apple's revenue and sales demand?", "ticker": "AAPL"},
        {"query": "Why is Tesla electric vehicle production in the news?", "ticker": "TSLA"},
        {"query": "What are Microsoft's cloud growth prospects?", "ticker": "MSFT"},
    ]
    
    print("\n" + "="*65)
    print("RUNNING DAY 8 RAG QUERY INTERFACE TESTS")
    print("="*65)
    
    for case in test_queries:
        t0 = time.time()
        res = engine.answer_question(case["query"], ticker=case["ticker"], top_k=3)
        latency = (time.time() - t0) * 1000
        
        print(f"\nQuery: '{case['query']}' | Ticker: {res['ticker']} | Latency: {latency:.2f}ms")
        print(f"ML Signal: Predicts {res['direction_prediction']} ({res['confidence_pct']:.1f}% confidence)")
        print(f"Retrieved Articles Count: {len(res['retrieved_articles'])}")
        print("\nGenerated Explanation:")
        print(res["answer"])
        print("-" * 65)

if __name__ == "__main__":
    test_rag_queries()
