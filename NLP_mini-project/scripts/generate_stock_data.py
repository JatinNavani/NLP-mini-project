import yfinance as yf
import pandas as pd
from pathlib import Path

# Create data directory if it doesn't exist
data_dir = Path('C:/NLP_Updated/NLP_mini-project/data')
data_dir.mkdir(exist_ok=True, parents=True)

# List of stocks to download
STOCKS = [
    # US Stocks
    "AAPL",     # Apple
    "MSFT",     # Microsoft
    "GOOGL",    # Google
    "AMZN",     # Amazon
    "META",     # Meta (Facebook)
    "TSLA",     # Tesla
    
    # Indian Stocks
    "RELIANCE.BO",  # Reliance Industries
    "TCS.BO",       # Tata Consultancy Services
    "INFY.BO",      # Infosys
    "HDFCBANK.BO",  # HDFC Bank
    "WIPRO.BO",     # Wipro
    "BHARTIARTL.BO" # Bharti Airtel
]

def download_stock_data():
    """Download 1 year of daily data for each stock and save to CSV"""
    print("Downloading stock data...")
    
    for ticker in STOCKS:
        try:
            print(f"Processing {ticker}...")
            
            # Download data
            df = yf.download(
                ticker,
                period="1y",
                interval="1d",
                auto_adjust=True,
                progress=False
            )
            
            if df.empty:
                print(f"No data found for {ticker}")
                continue
                
            # Reset index to make Date a column
            df.reset_index(inplace=True)
            
            # Save to CSV
            filename = f"{ticker.replace('.', '_')}_prices.csv"
            filepath = data_dir / filename
            df.to_csv(filepath, index=False)
            print(f"Saved {filepath}")
            
        except Exception as e:
            print(f"Error downloading {ticker}: {str(e)}")
            continue
            
    print("\nDone! Files saved in:", data_dir)

if __name__ == "__main__":
    download_stock_data()
