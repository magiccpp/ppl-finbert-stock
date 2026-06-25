import os
import json
import asyncio
import aiohttp
import numpy as np
import pandas as pd
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import RealDictCursor
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re
from collections import defaultdict
from scipy.optimize import minimize
import datetime
import torch

try:
    import intel_extension_for_pytorch as ipex
    _has_ipex = True
except ImportError:
    _has_ipex = False

# Load environment variables
load_dotenv()

class SP500NewsAnalyzer:
    def __init__(self):
        self.perplexity_api_key = os.getenv('PERPLEXITY_API_KEY')
        self.db_config = {
            'dbname': os.getenv('DB_NAME'),
            'user': os.getenv('DB_USER'),
            'password': os.getenv('DB_PASSWORD'),
            'host': os.getenv('DB_HOST'),
            'port': os.getenv('DB_PORT')
        }
        
        # Load valid S&P 500 tickers
        self.valid_tickers = self.load_sp500_tickers()
        
        # Select device: Intel XPU if available, else CPU
        if _has_ipex and torch.xpu.is_available():
            self.device = "xpu:0"
            print("Using Intel XPU for FinBERT inference")
        else:
            self.device = "cpu"
            print("Intel XPU not available, falling back to CPU")

        # Initialize FinBERT model
        self.finbert_tokenizer = AutoTokenizer.from_pretrained('ProsusAI/finbert')
        self.finbert_model = AutoModelForSequenceClassification.from_pretrained(
            'ProsusAI/finbert', use_safetensors=True
        )
        self.finbert_model = self.finbert_model.to(self.device)
        if _has_ipex and self.device == "xpu:0":
            try:
                self.finbert_model = ipex.optimize(self.finbert_model)
            except Exception as e:
                print(f"ipex.optimize skipped: {e}")
        self.finbert_model.eval()
        
        self.prompt = """Find out the noticeable news on S&P 500 market, the price fluctuation should NOT be part of the news. the answer must be in below json format:
[
{
"ID": "ticker_ID1",
"NEWS": "news text about ticker_ID1 in the past 24 hours shorter than 1000 words"
},
{
"ID": "ticker_ID2",
"NEWS": "news text about ticker_ID2 in the past 24 hours shorter than 1000 words"
},......
]
if the ticker doesn't have noticeable news in the past 24 hours, ignore it."""

    def load_sp500_tickers(self, file_path="tickers/sp_500.txt"):
        """Load valid S&P 500 tickers from file"""
        valid_tickers = set()
        
        try:
            if not os.path.exists(file_path):
                print(f"Warning: S&P 500 ticker file not found at {file_path}")
                print("Creating directory and sample file...")
                
                # Create directory if it doesn't exist
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                
                # Create a sample file with common S&P 500 tickers
                sample_tickers = [
                    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "NVDA", "TSLA", "META", 
                    "UNH", "JNJ", "XOM", "V", "PG", "JPM", "MA", "CVX", "HD", "PFE",
                    "ABBV", "BAC", "KO", "AVGO", "PEP", "TMO", "COST", "WMT", "DIS",
                    "ABT", "DHR", "VZ", "ADBE", "CRM", "NFLX", "CSCO", "ACN", "NKE",
                    "TXN", "LIN", "QCOM", "BMY", "PM", "RTX", "UPS", "HON", "SPGI",
                    "LOW", "AMGN", "ELV", "T", "INTU", "IBM", "GS", "CAT", "SBUX"
                ]
                
                with open(file_path, 'w') as f:
                    for ticker in sample_tickers:
                        f.write(ticker + '\n')
                
                print(f"Created sample S&P 500 file at {file_path}")
                print("Please update this file with the complete S&P 500 ticker list")
            
            # Read tickers from file
            with open(file_path, 'r') as f:
                for line in f:
                    ticker = line.strip().upper()
                    if ticker and not ticker.startswith('#'):  # Skip empty lines and comments
                        valid_tickers.add(ticker)
            
            print(f"Loaded {len(valid_tickers)} valid S&P 500 tickers")
            return valid_tickers
            
        except Exception as e:
            print(f"Error loading S&P 500 tickers: {e}")
            print("Using empty ticker list - all tickers will be considered invalid")
            return set()

    def validate_ticker(self, ticker):
        """Validate if ticker exists in S&P 500 list"""
        if not self.valid_tickers:
            print("Warning: No valid tickers loaded, accepting all tickers")
            return True
        
        ticker_upper = ticker.upper().strip()
        
        # Handle special cases like BRK.B -> BRK-B conversion
        ticker_variations = [
            ticker_upper,
            ticker_upper.replace('.', '-'),  # BRK.B -> BRK-B
            ticker_upper.replace('-', '.'),  # BRK-B -> BRK.B
        ]
        
        for variation in ticker_variations:
            if variation in self.valid_tickers:
                return True
        
        return False

    async def call_perplexity_api(self, session, prompt):
        """Call Perplexity API with the given prompt"""
        url = "https://api.perplexity.ai/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.perplexity_api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
        
        try:
            async with session.post(url, headers=headers, json=payload) as response:
                if response.status == 200:
                    result = await response.json()
                    return result['choices'][0]['message']['content']
                else:
                    print(f"API call failed with status {response.status}")
                    return None
        except Exception as e:
            print(f"Error calling Perplexity API: {e}")
            return None

    async def get_multiple_responses(self):
        """Get 10 responses from Perplexity API"""
        async with aiohttp.ClientSession() as session:
            tasks = [self.call_perplexity_api(session, self.prompt) for _ in range(10)]
            responses = await asyncio.gather(*tasks)
            return [r for r in responses if r is not None]

    def parse_json_response(self, response):
        """Parse JSON response from API, handling potential formatting issues"""
        try:
            # Try to find JSON array in the response
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                return json.loads(json_str)
            else:
                # If no JSON found, try parsing the entire response
                return json.loads(response)
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {e}")
            print(f"Response: {response}")
            return []

    def merge_responses(self, responses):
        """Merge multiple API responses into a single dataset with ticker validation"""
        merged_data = defaultdict(list)
        invalid_tickers = set()
        valid_ticker_count = 0
        
        for response in responses:
            parsed_data = self.parse_json_response(response)
            if parsed_data:
                for item in parsed_data:
                    if 'ID' in item and 'NEWS' in item:
                        ticker = item['ID'].strip().upper()
                        
                        # Validate ticker against S&P 500 list
                        if self.validate_ticker(ticker):
                            # Normalize ticker format
                            normalized_ticker = self.normalize_ticker(ticker)
                            merged_data[normalized_ticker].append(item['NEWS'])
                            valid_ticker_count += 1
                        else:
                            invalid_tickers.add(ticker)
        
        # Report validation results
        print(f"Ticker validation results:")
        print(f"  Valid tickers found: {len(merged_data)}")
        print(f"  Valid news items: {valid_ticker_count}")
        print(f"  Invalid tickers ignored: {len(invalid_tickers)}")
        
        if invalid_tickers:
            print(f"  Invalid tickers: {', '.join(sorted(invalid_tickers))}")
        
        return merged_data

    def normalize_ticker(self, ticker):
        """Normalize ticker format to match S&P 500 list"""
        ticker_upper = ticker.upper().strip()
        
        # Check which variation exists in our valid tickers
        variations = [
            ticker_upper,
            ticker_upper.replace('.', '-'),
            ticker_upper.replace('-', '.')
        ]
        
        for variation in variations:
            if variation in self.valid_tickers:
                return variation
        
        # If none found (shouldn't happen after validation), return original
        return ticker_upper

    def analyze_sentiment_with_finbert(self, text):
        """Analyze sentiment using FinBERT and return numerical score"""
        try:
            inputs = self.finbert_tokenizer(
                text, return_tensors="pt", truncation=True, max_length=512
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.finbert_model(**inputs).logits

            probs = torch.nn.functional.softmax(logits, dim=-1)[0]
            label_idx = probs.argmax().item()
            confidence = probs[label_idx].item()
            label = self.finbert_model.config.id2label[label_idx].lower()

            if label == 'positive':
                return confidence
            elif label == 'negative':
                return -confidence
            else:
                return 0.0

        except Exception as e:
            print(f"Error in sentiment analysis: {e}")
            return 0.0

    def setup_database(self):
        """Create database and table if they don't exist"""
        try:
            # Connect to PostgreSQL server (not specific database)
            conn = psycopg2.connect(
                dbname='postgres',  # Connect to default database first
                user=self.db_config['user'],
                password=self.db_config['password'],
                host=self.db_config['host'],
                port=self.db_config['port']
            )
            conn.autocommit = True
            cursor = conn.cursor()
            
            # Create database if it doesn't exist
            cursor.execute(f"SELECT 1 FROM pg_catalog.pg_database WHERE datname = '{self.db_config['dbname']}'")
            exists = cursor.fetchone()
            if not exists:
                cursor.execute(f"CREATE DATABASE {self.db_config['dbname']}")
                print(f"Created database: {self.db_config['dbname']}")
            
            cursor.close()
            conn.close()
            
            # Now connect to the target database
            conn = psycopg2.connect(**self.db_config)
            cursor = conn.cursor()
            
            # Create table if it doesn't exist
            create_table_query = """
            CREATE TABLE IF NOT EXISTS stock_sentiment (
                id SERIAL PRIMARY KEY,
                ticker VARCHAR(10) NOT NULL,
                news_text TEXT NOT NULL,
                sentiment_score FLOAT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
            cursor.execute(create_table_query)
            conn.commit()
            print("Database and table setup completed")
            
            cursor.close()
            conn.close()
            
        except Exception as e:
            print(f"Error setting up database: {e}")

    def insert_to_database(self, ticker, text, score):
        """Insert data into PostgreSQL database"""
        try:
            conn = psycopg2.connect(**self.db_config)
            cursor = conn.cursor()
            
            insert_query = """
            INSERT INTO stock_sentiment (ticker, news_text, sentiment_score)
            VALUES (%s, %s, %s)
            """
            cursor.execute(insert_query, (ticker, text, score))
            conn.commit()
            
            cursor.close()
            conn.close()
            
        except Exception as e:
            print(f"Error inserting to database: {e}")

    def get_historical_ema_scores(self, alpha=0.25):
        """Query all historical daily mean scores from DB and return EMA per ticker."""
        try:
            conn = psycopg2.connect(**self.db_config)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT ticker, created_at::date AS day, AVG(sentiment_score) AS daily_mean
                FROM stock_sentiment
                GROUP BY ticker, created_at::date
                ORDER BY ticker, day
            """)
            rows = cursor.fetchall()
            cursor.close()
            conn.close()
        except Exception as e:
            print(f"Error querying historical scores: {e}")
            return {}

        ticker_daily = defaultdict(list)
        for ticker, day, daily_mean in rows:
            ticker_daily[ticker].append((day, daily_mean))

        today = datetime.date.today()
        ema_scores = {}
        for ticker, day_scores in ticker_daily.items():
            ema = day_scores[0][1]
            for _, mean in day_scores[1:]:
                ema = alpha * mean + (1 - alpha) * ema

            # Penalize stale tickers: decay toward 0 for each day without news
            days_stale = (today - day_scores[-1][0]).days
            if days_stale >= 1:
                ema *= (1 - alpha) ** days_stale
                print(f"  {ticker}: staleness penalty applied ({days_stale}d, score -> {ema:.4f})")

            ema_scores[ticker] = ema

        return ema_scores

    def optimize_portfolio(self, ticker_scores, max_weight_per_ticker=0.20, cash_return=0.01,
                           diversification_factor=0.15):
        """
        Optimize portfolio to maximize expected return based on sentiment scores
        with constraints: max 20% per ticker, allow cash position.
        diversification_factor penalizes the Herfindahl concentration index of stock
        weights so the optimizer prefers spreading across more positions.
        """
        if not ticker_scores:
            print("No valid tickers with sentiment scores, recommending 100% cash")
            return [{"id": "__CASH__", "weight": 1.0}]
        
        # Filter out tickers with very negative scores or add minimum threshold
        filtered_scores = {k: v for k, v in ticker_scores.items() if v > -0.5}
        
        if not filtered_scores:
            print("No tickers with positive sentiment found, recommending cash")
            return [{"id": "__CASH__", "weight": 1.0}]
        
        tickers = list(filtered_scores.keys())
        scores = np.array(list(filtered_scores.values()))
        n_assets = len(tickers)
        
        # Normalize scores to create expected returns
        # Scale sentiment scores to reasonable return expectations (0% to 15% annual)
        min_score = np.min(scores)
        max_score = np.max(scores)
        
        if max_score == min_score:
            # If all scores are the same, use equal weights
            expected_returns = np.full(n_assets, cash_return + 0.05)
        else:
            # Scale scores to returns between cash_return and cash_return + 0.15
            normalized_scores = (scores - min_score) / (max_score - min_score)
            expected_returns = cash_return + normalized_scores * 0.15
        
        # Add cash as an option (index n_assets)
        tickers.append("__CASH__")
        expected_returns = np.append(expected_returns, cash_return)
        n_assets += 1
        
        def objective(weights):
            expected_return = np.dot(weights, expected_returns)
            # Penalize concentration: HHI of stock weights (excluding cash)
            # Lower HHI = more positions = better diversification
            hhi = np.sum(weights[:-1] ** 2)
            return -(expected_return - diversification_factor * hhi)
        
        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},  # weights sum to 1
        ]
        
        # Bounds: max 20% per stock ticker, up to 100% cash
        bounds = []
        for i, ticker in enumerate(tickers):
            if ticker == "__CASH__":
                bounds.append((0.0, 1.0))  # Cash can be up to 100%
            else:
                bounds.append((0.0, max_weight_per_ticker))  # Stocks max 20%
        
        # Enhanced initial guess to encourage diversification
        if n_assets <= 5:  # If few assets, try equal weighting
            x0 = np.ones(n_assets) / n_assets
        else:  # If many assets, start with more diversified approach
            stock_weight = min(max_weight_per_ticker, 1.0 / (n_assets - 1)) * 0.8
            x0 = np.full(n_assets, stock_weight)
            x0[-1] = max(0.0, 1.0 - np.sum(x0[:-1]))  # Remaining to cash
            x0 = x0 / np.sum(x0)  # Normalize
        
        # Try multiple optimization strategies
        best_result = None
        best_objective = float('inf')
        
        # Strategy 1: Standard optimization
        try:
            result1 = minimize(
                objective, x0, 
                method='SLSQP', 
                bounds=bounds, 
                constraints=constraints,
                options={'maxiter': 1000}
            )
            if result1.success and objective(result1.x) < best_objective:
                best_result = result1
                best_objective = objective(result1.x)
        except Exception as e:
            print(f"Optimization strategy 1 failed: {e}")
        
        # Strategy 2: Start with max diversification
        try:
            # Calculate how many stocks we can hold at max weight
            max_stocks = int(1.0 / max_weight_per_ticker)
            if len(tickers) - 1 >= max_stocks:  # -1 for cash
                # Select top performing stocks
                stock_indices = np.argsort(expected_returns[:-1])[-max_stocks:]
                x0_div = np.zeros(n_assets)
                for idx in stock_indices:
                    x0_div[idx] = max_weight_per_ticker
                remaining = 1.0 - np.sum(x0_div)
                x0_div[-1] = max(0, remaining)  # Rest in cash
                x0_div = x0_div / np.sum(x0_div)  # Normalize
                
                result2 = minimize(
                    objective, x0_div, 
                    method='SLSQP', 
                    bounds=bounds, 
                    constraints=constraints,
                    options={'maxiter': 1000}
                )
                if result2.success and objective(result2.x) < best_objective:
                    best_result = result2
                    best_objective = objective(result2.x)
        except Exception as e:
            print(f"Optimization strategy 2 failed: {e}")
        
        # Strategy 3: Conservative approach (more cash)
        try:
            x0_conservative = np.zeros(n_assets)
            # Only invest in top 3-5 stocks
            n_top_stocks = min(5, len(tickers) - 1)
            if n_top_stocks > 0:
                top_indices = np.argsort(expected_returns[:-1])[-n_top_stocks:]
                weight_per_stock = min(max_weight_per_ticker, 0.6 / n_top_stocks)
                for idx in top_indices:
                    x0_conservative[idx] = weight_per_stock
            x0_conservative[-1] = 1.0 - np.sum(x0_conservative[:-1])  # Rest in cash
            
            result3 = minimize(
                objective, x0_conservative, 
                method='SLSQP', 
                bounds=bounds, 
                constraints=constraints,
                options={'maxiter': 1000}
            )
            if result3.success and objective(result3.x) < best_objective:
                best_result = result3
                best_objective = objective(result3.x)
        except Exception as e:
            print(f"Optimization strategy 3 failed: {e}")
        
        # Process the best result
        if best_result and best_result.success:
            portfolio = []
            total_weight = 0
            
            for i, ticker in enumerate(tickers):
                weight = float(best_result.x[i])
                if weight > 0.01:  # Only include weights > 1%
                    portfolio.append({
                        "id": ticker,
                        "weight": round(weight, 4)
                    })
                    total_weight += weight
            
            # Ensure we have a diversified portfolio
            stock_positions = [p for p in portfolio if p["id"] != "__CASH__"]
            
            print(f"Portfolio optimization successful!")
            print(f"Expected return: {-best_objective:.4f}")
            print(f"Number of stock positions: {len(stock_positions)}")
            print(f"Total allocated weight: {total_weight:.4f}")
            
            return portfolio
        else:
            print("All optimization strategies failed, using heuristic approach")
            return self._create_heuristic_portfolio(tickers[:-1], expected_returns[:-1], max_weight_per_ticker)

    def _create_heuristic_portfolio(self, tickers, expected_returns, max_weight_per_ticker):
        """Create portfolio using heuristic approach when optimization fails"""
        portfolio = []
        
        if len(tickers) == 0:
            return [{"id": "__CASH__", "weight": 1.0}]
        
        # Sort tickers by expected return
        sorted_indices = np.argsort(expected_returns)[::-1]  # Descending order
        
        allocated_weight = 0.0
        n_positions = min(len(tickers), int(1.0 / max_weight_per_ticker))
        
        for i in range(n_positions):
            if allocated_weight >= 0.8:  # Don't allocate more than 80% to stocks
                break
                
            idx = sorted_indices[i]
            ticker = tickers[idx]
            
            # Allocate weight based on rank and remaining capacity
            remaining_capacity = 0.8 - allocated_weight
            weight = min(max_weight_per_ticker, remaining_capacity / (n_positions - i))
            
            if weight > 0.01:
                portfolio.append({
                    "id": ticker,
                    "weight": round(weight, 4)
                })
                allocated_weight += weight
        
        # Add cash for remaining weight
        cash_weight = 1.0 - allocated_weight
        if cash_weight > 0.01:
            portfolio.append({
                "id": "__CASH__",
                "weight": round(cash_weight, 4)
            })
        
        return portfolio


    # Update the save_portfolio_to_json method signature and default parameter:
    def save_portfolio_to_json(self, portfolio, filename=None):
        """Save portfolio to JSON file"""
        try:
            # Generate filename with current date if not provided
            if filename is None:
                current_date = datetime.datetime.now().strftime("%Y%m%d")
                filename = f"output/tickers_to_buy_{current_date}.json"
                
            with open(filename, 'w') as f:
                json.dump(portfolio, f, indent=2)
            print(f"Portfolio saved to {filename}")
            
            # Print portfolio summary
            print("\nPortfolio Summary:")
            print("-" * 50)
            stock_weight = 0
            cash_weight = 0
            
            for position in portfolio:
                if position["id"] == "__CASH__":
                    cash_weight = position["weight"]
                    print(f"{'Cash':<15}: {position['weight']*100:>6.2f}%")
                else:
                    stock_weight += position["weight"]
                    print(f"{position['id']:<15}: {position['weight']*100:>6.2f}%")
            
            print("-" * 50)
            print(f"{'Total Stocks':<15}: {stock_weight*100:>6.2f}%")
            print(f"{'Total Cash':<15}: {cash_weight*100:>6.2f}%")
            print(f"{'Number of stocks':<15}: {len([p for p in portfolio if p['id'] != '__CASH__'])}")
            
        except Exception as e:
            print(f"Error saving portfolio: {e}")

    async def run_analysis(self):
        """Main function to run the entire analysis"""
        print("Starting S&P 500 news analysis...")
        print(f"Loaded {len(self.valid_tickers)} valid S&P 500 tickers for validation")
        
        # Setup database
        self.setup_database()
        
        # Get responses from Perplexity API
        print("Fetching responses from Perplexity API...")
        responses = await self.get_multiple_responses()
        print(f"Received {len(responses)} responses")
        
        # Merge responses with ticker validation
        merged_data = self.merge_responses(responses)
        print(f"Found valid news for {len(merged_data)} S&P 500 tickers")
        
        if not merged_data:
            print("No valid S&P 500 tickers found in responses. Creating cash-only portfolio.")
            portfolio = [{"id": "__CASH__", "weight": 1.0}]
            self.save_portfolio_to_json(portfolio)
            return portfolio
        
        # Analyze sentiment and store scores in database
        for ticker, news_list in merged_data.items():
            print(f"Analyzing sentiment for {ticker}...")
            for news_text in news_list:
                score = self.analyze_sentiment_with_finbert(news_text)
                self.insert_to_database(ticker, news_text, score)

        # Compute EMA scores from full historical data (7-day span, alpha=0.25)
        ticker_scores = self.get_historical_ema_scores()
        print(f"Sentiment analysis completed for {len(ticker_scores)} validated tickers")
        print("Ticker sentiment scores:")
        for ticker, score in sorted(ticker_scores.items(), key=lambda x: x[1], reverse=True):
            print(f"  {ticker}: {score:.4f}")
        
        # Optimize portfolio
        print("\nOptimizing portfolio...")
        portfolio = self.optimize_portfolio(ticker_scores)
        
        # Save portfolio to JSON
        self.save_portfolio_to_json(portfolio)
        
        print("\nAnalysis completed!")
        
        return portfolio

# Main execution
async def main():
    analyzer = SP500NewsAnalyzer()
    portfolio = await analyzer.run_analysis()
    return portfolio

if __name__ == "__main__":
    # Run the analysis
    portfolio = asyncio.run(main())
