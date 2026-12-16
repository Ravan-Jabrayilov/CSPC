import pandas as pd

df = pd.read_csv("results/events.csv")

lines = ["Earthquake Analysis Report", "=" * 26]
for _, row in df.iterrows():
    lines.append(
        f"{row['event']}: t_P = {row['t_P']:.2f} s, t_S = {row['t_S']:.2f} s, "
        f"distance R = {row['R_km']:.2f} km, PGV = {row['PGV_cms']:.3f} cm/s, "
        f"magnitude M = {row['M']:.2f}"
    )

closer = df.loc[df["R_km"].idxmin(), "event"]
stronger = df.loc[df["M"].idxmax(), "event"]
lines.append("")
lines.append(f"Closer earthquake: {closer}")
lines.append(f"Stronger earthquake: {stronger}")

with open("results/report.txt", "w") as f:
    f.write("\n".join(lines) + "\n")