import argparse
import pandas as pd

def main():
    parser = argparse.ArgumentParser(
        description="Convert a Parquet file to an Excel (.xlsx) file"
    )
    parser.add_argument("input_parquet", help="Input Parquet file")
    parser.add_argument("output_xlsx", help="Output Excel (.xlsx) file")

    args = parser.parse_args()

    df = pd.read_parquet(args.input_parquet)
    df.to_excel(args.output_xlsx, index=False)

if __name__ == "__main__":
    main()