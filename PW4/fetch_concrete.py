import os
from ucimlrepo import fetch_ucirepo


def main():
    # A1. Load the UCI Concrete Compressive Strength dataset (id=165)
    concrete = fetch_ucirepo(id=165)

    X = concrete.data.features
    y = concrete.data.targets

    print("=== Metadata ===")
    print(concrete.metadata)
    print("\n=== Variables ===")
    print(concrete.variables)

    # Rename columns by position to match the order in concrete.variables
    X = X.copy()
    X.columns = [
        "cement",
        "slag",
        "ash",
        "water",
        "superplastic",
        "coarse_agg",
        "fine_agg",
        "age",
    ]
    y = y.iloc[:, 0].rename("strength")

    os.makedirs("data", exist_ok=True)
    df = X.assign(strength=y)
    df.to_csv("data/concrete.csv", index=False)
    print(f"\nSaved {len(df)} rows to data/concrete.csv")


if __name__ == "__main__":
    main()