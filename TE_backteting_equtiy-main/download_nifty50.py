import requests
import pandas as pd
import json
import time
from datetime import date
from pathlib import Path

URL = (
    "https://www.niftyindices.com/"
    "Backpage.aspx/getHistoricaldatatabletoString"
)

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/json; charset=UTF-8",
    "Referer": "https://www.niftyindices.com/reports/historical-data",
    "X-Requested-With": "XMLHttpRequest",
    "Accept": "application/json"
}

START_YEAR = 1996
END_YEAR = 2026

session = requests.Session()
session.headers.update(HEADERS)

all_data = []
failed_years = []


def download_year(year):
    start = date(year, 1, 1)
    end = min(date(year, 12, 31), date.today())

    payload = {
        "cinfo": json.dumps({
            "name": "NIFTY 50",
            "startDate": start.strftime("%d-%b-%Y"),
            "endDate": end.strftime("%d-%b-%Y"),
            "indexName": "NIFTY 50"
        })
    }

    for attempt in range(3):
        try:
            response = session.post(
                URL,
                json=payload,
                timeout=60
            )

            response.raise_for_status()

            data = response.json()["d"]

            if isinstance(data, str):
                data = json.loads(data)

            if not data:
                raise ValueError("No records returned")

            df = pd.DataFrame(data)

            df = df.rename(columns={
                "HistoricalDate": "Date",
                "OPEN": "Open",
                "HIGH": "High",
                "LOW": "Low",
                "CLOSE": "Close"
            })

            df = df[
                ["Date", "Open", "High", "Low", "Close"]
            ].copy()

            df["Date"] = pd.to_datetime(
                df["Date"],
                format="%d %b %Y",
                errors="raise"
            )

            for col in ["Open", "High", "Low", "Close"]:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(",", ""),
                    errors="coerce"
                )

            df = df[
                (df["Date"].dt.date >= start) &
                (df["Date"].dt.date <= end)
            ]

            df = df.dropna(subset=["Close"])
            df = df[df["Close"] > 0]

            if df.empty:
                raise ValueError("No valid closing prices")

            print(f"{year}: {len(df)} records downloaded")

            return df

        except Exception as error:
            print(
                f"{year}: Attempt {attempt + 1} failed: {error}"
            )
            time.sleep(5 * (attempt + 1))

    return None


for year in range(START_YEAR, END_YEAR + 1):
    print(f"\nDownloading NIFTY 50: {year}")

    result = download_year(year)

    if result is not None:
        all_data.append(result)
    else:
        failed_years.append(year)

    time.sleep(3)


if not all_data:
    raise SystemExit("Download failed. No CSV created.")

final_df = pd.concat(all_data, ignore_index=True)

final_df = (
    final_df
    .drop_duplicates(subset=["Date"])
    .sort_values("Date")
    .reset_index(drop=True)
)

# Preserve missing historical OHLC values.
# Never fabricate prices or volume.

complete = final_df[
    ["Open", "High", "Low", "Close"]
].notna().all(axis=1)

invalid = complete & (
    (final_df["High"] < final_df[["Open", "Low", "Close"]].max(axis=1)) |
    (final_df["Low"] > final_df[["Open", "High", "Close"]].min(axis=1)) |
    (final_df[["Open", "High", "Low", "Close"]].min(axis=1) <= 0)
)

print("Invalid OHLC rows:", int(invalid.sum()))
print("Missing OHLC values:")
print(final_df.isna().sum())

output = Path("NIFTY50_downloaded.csv")

final_df.to_csv(
    output,
    index=False,
    date_format="%Y-%m-%d"
)

print("\n" + "=" * 50)
print("DOWNLOAD SUMMARY")
print("=" * 50)

print("Total records:", len(final_df))
print("Start date:", final_df["Date"].min().date())
print("End date:", final_df["Date"].max().date())
print("Failed years:", failed_years)
print("Saved to:", output.resolve())

print("\nRecords per year:")
print(final_df.groupby(final_df["Date"].dt.year).size())

if failed_years or invalid.any():
    print("\nWARNING: Dataset requires review before use.")
else:
    print("\nDownload finished. Verify coverage before use.")

