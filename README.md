# Monty_carlo_European-Binary_options-analysis
this is pretty self-explanatory; it will showcase how the minimum timestep for optimal precision in different schemes vary and show an interesting result that the Milstein approach is often further off the exact solution compared to the EM apprach.
```
# exam 2 Ben Hayat
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# --- Parameters ---
np.random.seed(42)
s0 = 100
K = 100
T = 1.0
sigma = 0.2
r = 0.05
Npaths = 50000

# --- Black-Scholes closed form prices ---
def bs_call_price(S0, K, T, r, sigma):
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

def bs_binary_call_price(S0, K, T, r, sigma):
    d2 = (np.log(S0/K) + (r - 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return np.exp(-r*T) * norm.cdf(d2)

bs_euro = bs_call_price(s0, K, T, r, sigma)
bs_binary = bs_binary_call_price(s0, K, T, r, sigma)

# --- Simulation schemes (terminal only) ---
def simulate_terminal_EM(num_steps, num_paths=Npaths):
    dt = T / num_steps
    S = np.full(num_paths, s0, dtype=float)  # ensure float dtype
    for _ in range(num_steps):
        phi = np.random.randn(num_paths)
        S *= (1 + r*dt + sigma*np.sqrt(dt)*phi)
    return S

def simulate_terminal_M(num_steps, num_paths=Npaths):
    dt = T / num_steps
    S = np.full(num_paths, s0, dtype=float)  # ensure float dtype
    for _ in range(num_steps):
        phi = np.random.randn(num_paths)
        dw = np.sqrt(dt) * phi
        S *= (1 + r*dt + sigma*dw + 0.5*sigma**2*(dw**2 - dt))
    return S
    
    # --- Error analysis across step sizes ---
steps_list = [12, 52, 252, 1000, 5000]
errors_EM_euro = []
errors_M_euro = []
errors_EM_binary = []
errors_M_binary = []

for steps in steps_list:
    np.random.seed(42)  # reset for reproducibility
    S_EM = simulate_terminal_EM(steps)
    np.random.seed(42)
    S_M = simulate_terminal_M(steps)

    # European call payoffs
    payoff_EM = np.maximum(S_EM - K, 0)
    payoff_M = np.maximum(S_M - K, 0)

    est_EM = np.exp(-r*T) * np.mean(payoff_EM)
    est_M = np.exp(-r*T) * np.mean(payoff_M)

    errors_EM_euro.append(100 * abs(est_EM - bs_euro)/bs_euro)
    errors_M_euro.append(100 * abs(est_M - bs_euro)/bs_euro)

    # Binary call payoffs
    payoff_EM_bin = (S_EM > K).astype(float)
    payoff_M_bin = (S_M > K).astype(float)

    est_EM_bin = np.exp(-r*T) * np.mean(payoff_EM_bin)
    est_M_bin = np.exp(-r*T) * np.mean(payoff_M_bin)

    errors_EM_binary.append(100 * abs(est_EM_bin - bs_binary)/bs_binary)
    errors_M_binary.append(100 * abs(est_M_bin - bs_binary)/bs_binary)

# --- Plot European call errors ---
plt.figure(figsize=(8,6))
plt.loglog([T/s for s in steps_list], errors_EM_euro, marker='o', label='Euler-Maruyama % error')
plt.loglog([T/s for s in steps_list], errors_M_euro, marker='s', label='Milstein % error')

plt.title("Percentage Error in European Call Option Price vs Δt")
plt.xlabel("Δt = T / Nsteps (log scale)")
plt.ylabel("Percentage error (%) (log scale)")
plt.legend()
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.show()

# --- Plot Binary call errors ---
plt.figure(figsize=(8,6))
plt.loglog([T/s for s in steps_list], errors_EM_binary, marker='o', label='Euler-Maruyama % error')
plt.loglog([T/s for s in steps_list], errors_M_binary, marker='s', label='Milstein % error')

plt.title("Percentage Error in Binary Call Option Price vs Δt")
plt.xlabel("Δt = T / Nsteps (log scale)")
plt.ylabel("Percentage error (%) (log scale)")
plt.legend()
```
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.show()
