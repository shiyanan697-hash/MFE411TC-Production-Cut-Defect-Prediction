"""Command-line entry point for the production-cut defect analysis."""

from argparse import ArgumentParser
from src.analysis import save_outputs


def main():
    """Parse command-line arguments and execute the complete analysis workflow."""
    parser = ArgumentParser(description="Train and evaluate defect-prediction models.")
    parser.add_argument("--data", required=True, help="Path to the confidential Cut.csv file.")
    parser.add_argument("--output", default="results", help="Directory for generated results.")
    args = parser.parse_args()
    save_outputs(args.data, args.output)
    print(f"Analysis completed. Results were saved to {args.output}.")


if __name__ == "__main__":
    main()
