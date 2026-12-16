import os
import numpy as np
import pandas as pd


def bandpass(x, fs, a=0.5, b=10.0):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, fs, win_s=0.5):
    w = int(win_s * fs)
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def analyse(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    Z, N, E = d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
    fs = 1 / (t[1] - t[0])

    Z_c = bandpass(Z, fs, 0.5, 10.0)
    N_c = bandpass(N, fs, 0.5, 10.0)
    E_c = bandpass(E, fs, 0.5, 10.0)

    env_Z = envelope(Z_c, fs, 0.5)
    env_H = envelope(np.sqrt(N_c**2 + E_c**2), fs, 0.5)

    t_P = t[np.argmax(env_Z > 0.05 * env_Z.max())]
    after_P = t > t_P + 2.0
    t_S = t[after_P][np.argmax(env_H[after_P] > 0.10 * env_H.max())]

    vP, vS = 6.2, 3.6
    R = (t_S - t_P) / (1 / vS - 1 / vP)

    PGV = np.max(np.sqrt(N**2 + E**2)) * 100
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

    return {"event": os.path.basename(csv_file), "t_P": t_P, "t_S": t_S, "R_km": R, "PGV_cms": PGV, "M": M}


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    rows = [analyse("data/seismogram_A.csv"), analyse("data/seismogram_B.csv")]
    df = pd.DataFrame(rows)
    df.to_csv("results/events.csv", index=False)
    print(df.round(3).to_string(index=False))