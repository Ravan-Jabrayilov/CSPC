import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram

os.makedirs("results", exist_ok=True)


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, fs, win_s=0.5):
    w = int(win_s * fs)
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


# 1. Look at the record
d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z, N, E = d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
fs = 1 / (t[1] - t[0])

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
for ax, ch, name in zip(axes, [Z, N, E], ["Z", "N", "E"]):
    ax.plot(t, ch * 1000, lw=0.6)
    ax.set_ylabel(f"{name} (mm/s)")
axes[-1].set_xlabel("Time (s)")
plt.tight_layout(); plt.savefig("results/1_record.png", dpi=150); plt.close()

# 2. The spectrum
n_pts = len(Z)
X_Z = np.fft.fft(Z)
f = np.fft.fftfreq(n_pts, d=1 / fs)
amp = np.abs(X_Z) / n_pts * 2

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(amp); axes[0].set(xlabel="Array index", ylabel="Amplitude", title="FFT vs. index")
axes[1].plot(f, amp); axes[1].set(xlabel="Frequency (Hz)", ylabel="Amplitude", title="FFT vs. fftfreq")
plt.tight_layout(); plt.savefig("results/2a_fft_index_vs_freq.png", dpi=150); plt.close()

q_mask = t <= 60
n_q = np.sum(q_mask)
f_q = np.fft.fftfreq(n_q, d=1 / fs)
amp_q = np.abs(np.fft.fft(Z[q_mask])) / n_q * 2
keep_q, keep_all = f_q > 0, f > 0

plt.figure(figsize=(7, 4))
plt.loglog(f[keep_all], amp[keep_all], label="Whole record", alpha=0.8)
plt.loglog(f_q[keep_q], amp_q[keep_q], label="Quiet (first 60 s)", alpha=0.8)
plt.xlabel("Frequency (Hz)"); plt.ylabel("Amplitude"); plt.legend()
plt.tight_layout(); plt.savefig("results/2b_spectrum_loglog.png", dpi=150); plt.close()

# 3. Inverse transform and manual band-pass filter
print("Step 3a ifft(fft(Z)) == Z:", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))
Z_clean = bandpass(Z, fs, 0.5, 10.0)
N_clean = bandpass(N, fs, 0.5, 10.0)
E_clean = bandpass(E, fs, 0.5, 10.0)

plt.figure(figsize=(10, 3.5))
plt.plot(t, (Z - Z_clean) * 1000, lw=0.6)
plt.xlabel("Time (s)"); plt.ylabel("Z - clean (mm/s)"); plt.title("Removed signal")
plt.tight_layout(); plt.savefig("results/3c_removed.png", dpi=150); plt.close()

# 4. Envelope
env_Z = envelope(Z_clean, fs, 0.5)
H_clean = np.sqrt(N_clean**2 + E_clean**2)
env_H = envelope(H_clean, fs, 0.5)

plt.figure(figsize=(10, 4))
for w_s in [0.05, 0.5, 5.0]:
    plt.plot(t, envelope(Z_clean, fs, w_s) * 1000, label=f"window={w_s} s", alpha=0.85)
plt.xlabel("Time (s)"); plt.ylabel("Envelope (mm/s)"); plt.legend()
plt.tight_layout(); plt.savefig("results/4_envelopes.png", dpi=150); plt.close()

# 5. Arrival times
t_P = t[np.argmax(env_Z > 0.05 * env_Z.max())]
after_P = t > t_P + 2.0
t_S = t[after_P][np.argmax(env_H[after_P] > 0.10 * env_H.max())]

peaks, _ = find_peaks(env_H, height=0.5 * env_H.max(), distance=int(2 * fs))
t_S_max = t[peaks[0]]
print(f"Step 5: t_P={t_P:.2f} s, t_S={t_S:.2f} s, max(env_H)={t_S_max:.2f} s")

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
for ax, ch, name in zip(axes, [Z_clean, N_clean, E_clean], ["Z", "N", "E"]):
    ax.plot(t, ch * 1000, lw=0.6)
    ax.axvline(t_P, color="blue", ls="--", label="t_P")
    ax.axvline(t_S, color="red", ls="--", label="t_S")
    ax.set_ylabel(f"{name} (mm/s)")
axes[0].legend()
axes[-1].set_xlabel("Time (s)")
plt.tight_layout(); plt.savefig("results/5_arrivals.png", dpi=150); plt.close()

# 6. Distance & origin time
vP, vS = 6.2, 3.6
R = (t_S - t_P) / (1 / vS - 1 / vP)
dR_1s = 1.0 / (1 / vS - 1 / vP)
t_origin = t_P - R / vP
print(f"Step 6: R={R:.2f} km (1 s error -> +/-{dR_1s:.2f} km), origin={t_origin:.2f} s")

# 7. Spectrogram
f_sp, ts_sp, S_sp = spectrogram(Z, fs=fs, nperseg=256)
plt.figure(figsize=(9, 4))
plt.pcolormesh(ts_sp, f_sp, 10 * np.log10(S_sp + 1e-20), shading="auto")
plt.ylim(0, 10); plt.colorbar(label="Power (dB)")
plt.xlabel("Time (s)"); plt.ylabel("Frequency (Hz)"); plt.title("Spectrogram of raw Z")
plt.tight_layout(); plt.savefig("results/7_spectrogram.png", dpi=150); plt.close()

# 8. Magnitude
PGV = np.max(np.sqrt(N**2 + E**2)) * 100
M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55
print(f"Step 8: PGV={PGV:.4f} cm/s, M={M:.2f}")