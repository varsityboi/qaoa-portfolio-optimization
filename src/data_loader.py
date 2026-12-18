
import yfinance as yf

stocks = [
    "AAPL", "MSFT", "GOOGL", "AMZN",
    "NVDA", "META", "JPM", "TSLA"
]

def download_stock_data(period="2y"):
    data = yf.download(
        stocks,
        period=period,
        auto_adjust=True,
        threads=False,
        progress=False
    )

    prices = data["Close"]

    if prices.isnull().any().any():
        raise ValueError("Missing stock price data detected")

    return prices


if __name__ == "__main__":
    prices = download_stock_data()
    print(prices.head())
    print("\nDataset shape:", prices.shape)
