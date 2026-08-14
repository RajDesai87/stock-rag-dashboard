import json

def inspect_backtest_results(filepath="data/processed/backtest_results.json"):
    with open(filepath, "r") as f:
        data = json.load(f)
        
    print("\n" + "="*60)
    print("DAY 7 BACKTEST SUMMARY CHECK")
    print("="*60)
    print(f"Benchmark Buy-and-Hold Return:  {data['benchmark_return_pct']:+.2f}%")
    print(f"Model Trading Strategy Return: {data['strategy_return_pct']:+.2f}%")
    print(f"Strategy Outperformance:       {data['outperformance_pct']:+.2f}%")
    print(f"Annualized Sharpe Ratio:        {data['sharpe_ratio']:.2f}")
    print(f"Maximum Drawdown:              {data['max_drawdown_pct']:.2f}%")

if __name__ == "__main__":
    inspect_backtest_results()
