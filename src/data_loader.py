
import yfinance as yf

stocks = [
    "AAPL", "MSFT", "GOOGL", "AMZN",
    "NVDA", "META", "JPM", "TSLA"
]

def download_stock_data(period="2y", tickers=None):
    tickers = list(tickers) if tickers is not None else stocks

    data = yf.download(
        tickers,
        period=period,
        auto_adjust=True,
        threads=False,
        progress=False
    )

    if data is None or data.empty:
        raise ValueError(
            "No price data was returned. Check the ticker symbols "
            "and your internet connection."
        )

    prices = data["Close"]

    if prices.isnull().any().any():
        empty = [t for t in prices.columns if prices[t].isnull().all()]
        partial = [
            t for t in prices.columns
            if prices[t].isnull().any() and t not in empty
        ]

        details = []
        if empty:
            details.append("no data for " + ", ".join(empty))
        if partial:
            details.append(
                "incomplete history for " + ", ".join(partial)
                + " (try a shorter period)"
            )

        raise ValueError(
            "Missing stock price data detected: " + "; ".join(details)
        )

    return prices


if __name__ == "__main__":
    prices = download_stock_data()
    print(prices.head())
    print("\nDataset shape:", prices.shape)
