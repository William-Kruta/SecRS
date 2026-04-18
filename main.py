from secrs.ticker import Ticker


obj = Ticker("AAPL")

info = obj.info
inc = obj.income_statement
print(inc.data)
