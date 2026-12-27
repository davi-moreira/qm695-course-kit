# Course kit: Agentic AI for Business Analytics

The files that the course notebooks download: a small toolkit and the data. You do not need to download anything by hand. Every notebook does it for you.

| Folder or file | What it holds |
|---|---|
| `agentkit.py` | The toolkit: connect to a free model, run an agent, print its steps, check an answer |
| `data/caseys/` | Quarterly results of Casey's General Stores, and the reports they come from |
| `data/iowa/` | One year of liquor orders from Iowa stores to the State |
| `data/nb10/` | Invented recordings for the guardrails notebook |
| `challenges/` | The class Challenges, locked. The class code opens them during class |
| `saved_runs/` | Recorded runs of the course examples, for reading a notebook without a key |

## Sources and credit

**Casey's General Stores.** Annual and quarterly reports (Forms 10-K and 10-Q) and results releases (Form 8-K), as filed with the U.S. Securities and Exchange Commission, https://www.sec.gov/edgar. The tables were built from these filings. Text was extracted from the original pages, so the layout is different. This course is not connected with Casey's.

**Iowa liquor sales.** "Iowa Liquor Sales, 2025" and "Iowa Liquor Sales, 2026," Iowa Department of Revenue, Alcohol Operations Bureau, Iowa Data Hub (https://data.iowa.gov/catalog/dataset/1263). License: CC BY 4.0. Changes: two files joined, December 2025 to November 2026 kept, 18 of 23 columns kept, rows sorted by date.

Some Challenge files hold changed copies of these data. They are marked as changed inside the notebooks, and must not be used as facts about a company or the State.

## Your key

Never write an API key in a notebook, a file, or a message. The toolkit reads it from Colab Secrets and never prints it.
