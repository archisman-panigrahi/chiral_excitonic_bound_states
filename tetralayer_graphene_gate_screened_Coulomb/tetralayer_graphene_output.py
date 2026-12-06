# Add argparse and plotting imports
import torch
import numpy as np
import time
import sys
import argparse
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
# 1. Setup Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Calculating on: {device}")
torch.cuda.empty_cache()
a0 = 2.46           # Lattice constant (A)
eps = 4             # Effective dielectric constant
e2 = 14.4           # e^2 / (4 pi eps_0) in eV * A

# Slonczewski-Weiss-McClure (SWMc) tight-binding parameters (eV)
gamma0 = 3.16       # Nearest-neighbor intralayer
gamma1 = 0.38       # Nearest-neighbor interlayer
gamma2 = -0.015     # Next-nearest interlayer
gamma3 = 0.29       # Trigonal warping
gamma4 = 0.141      # Electron-hole asymmetry
offset = 0.0

######## INPUT ######

v0 = (np.sqrt(3) / 2) * a0 * gamma0 
v3 = (np.sqrt(3) / 2) * a0 * gamma3 
v4 = (np.sqrt(3) / 2) * a0 * gamma4 

VH_intra = 0.00; VH_inter = 0.05

# ==========================================================
# PyTorch Grid Setup
# ==========================================================

# Argument parsing
parser = argparse.ArgumentParser(description="Tetralayer BSE calculation")
parser.add_argument("U", type=float, help="Potential difference U")
parser.add_argument("eps", type=float, help="Dielectric constant")
parser.add_argument("dd", type=float, help="Gate distance (A)")
parser.add_argument("--show-plot", action="store_true", help="Show angular momentum decomposition plots")
args = parser.parse_args()

U = np.float32(args.U)
Nk = 61
eps = np.float32(args.eps)
dd = np.float32(args.dd)
k_max = 0.14
show_plot = args.show_plot

filename = f"out_{eps:.3f}_{dd:.3f}_{U:.3f}.npz"

# Create grid directly on the GPU
k_1d = torch.linspace(-k_max, k_max, Nk, dtype=torch.float64, device=device)
KX, KY = np.meshgrid(k_1d, k_1d)

dk2 = (k_1d[1] - k_1d[0])**2
KX, KY = torch.meshgrid(k_1d, k_1d, indexing='xy')

K_square = torch.column_stack([KX.ravel(), KY.ravel()])
valid = torch.norm(K_square, dim=1) <= k_max
K_vecs = K_square[valid]
N_pts = K_vecs.shape[0]

print(f"GPU Grid Setup: {N_pts} valid points.")

# ==========================================================
# 3. Batched SWMc Hamiltonian
# ==========================================================
pi = K_vecs[:, 0] + 1j * K_vecs[:, 1]
pi_dag = K_vecs[:, 0] - 1j * K_vecs[:, 1]

u1, u2, u3, u4 = U/2, U/6, -U/6, -U/2

# Initialize complex tensor on GPU
H = torch.zeros((N_pts, 8, 8), dtype=torch.complex128, device=device)
rdtype = H.real.dtype
u1_t = torch.as_tensor(u1, dtype=rdtype, device=device)
u2_t = torch.as_tensor(u2, dtype=rdtype, device=device)
u3_t = torch.as_tensor(u3, dtype=rdtype, device=device)
u4_t = torch.as_tensor(u4, dtype=rdtype, device=device)
if(True):
    # --- Intralayer nearest-neighbor hopping: v0*pi^\dagger / v0*pi ---
    H[:,0, 1] = v0 * pi_dag   # A1-B1
    H[:,2, 3] = v0 * pi_dag   # A2-B2
    H[:,4, 5] = v0 * pi_dag   # A3-B3
    H[:,6, 7] = v0 * pi_dag   # A4-B4

    # --- Interlayer gamma1 dimer hopping ---
    H[:,1, 2] = gamma1        # B1-A2
    H[:,3, 4] = gamma1        # B2-A3
    H[:,5, 6] = gamma1        # B3-A4

    # --- Trigonal warping gamma3 ---
    H[:,0, 3] = v3 * pi       # A1-B2
    H[:,2, 5] = v3 * pi       # A2-B3
    H[:,4, 7] = v3 * pi       # A3-B4

    # --- Electron-hole asymmetry gamma4 ---
    H[:,0, 2] = -v4 * pi_dag  # A1-A2
    H[:,1, 3] = -v4 * pi_dag  # B1-B2
    H[:,2, 4] = -v4 * pi_dag  # A2-A3
    H[:,3, 5] = -v4 * pi_dag  # B2-B3
    H[:,4, 6] = -v4 * pi_dag  # A3-A4
    H[:,5, 7] = -v4 * pi_dag  # B3-B4

    # --- Next-nearest-layer gamma2 ---
    # This is the key correction relative to your code:
    # gamma2 couples A1<->B3 and A2<->B4
    H[:,0, 5] = gamma2        # A1-B3
    H[:,2, 7] = gamma2        # A2-B4

    # Hermitian completion
    H = (H + torch.permute(torch.conj(H),(0,2,1))) ### H + H^{*}.T

    H[:,0, 0] = u1_t   # A1
    H[:,1, 1] = u1_t   # B1
    H[:,2, 2] = u2_t   # A2
    H[:,3, 3] = u2_t   # B2
    H[:,4, 4] = u3_t   # A3
    H[:,5, 5] = u3_t   # B3
    H[:,6, 6] = u4_t   # A4
    H[:,7, 7] = u4_t   # B4

pi_opp = -K_vecs[:, 0] + 1j * K_vecs[:, 1]
pi_dag_opp = -K_vecs[:, 0] - 1j * K_vecs[:, 1]

u1, u2, u3, u4 = U/2, U/6, -U/6, -U/2

# Initialize complex tensor on GPU
H_opp = torch.zeros((N_pts, 8, 8), dtype=torch.complex128, device=device)
rdtype = H_opp.real.dtype
u1_t = torch.as_tensor(u1, dtype=rdtype, device=device)
u2_t = torch.as_tensor(u2, dtype=rdtype, device=device)
u3_t = torch.as_tensor(u3, dtype=rdtype, device=device)
u4_t = torch.as_tensor(u4, dtype=rdtype, device=device)
if(True):
    # --- Intralayer nearest-neighbor hopping: v0*pi^\dagger / v0*pi ---
    H_opp[:,0, 1] = v0 * pi_dag_opp   # A1-B1
    H_opp[:,2, 3] = v0 * pi_dag_opp   # A2-B2
    H_opp[:,4, 5] = v0 * pi_dag_opp   # A3-B3
    H_opp[:,6, 7] = v0 * pi_dag_opp   # A4-B4

    # --- Interlayer gamma1 dimer hopping ---
    H_opp[:,1, 2] = gamma1        # B1-A2
    H_opp[:,3, 4] = gamma1        # B2-A3
    H_opp[:,5, 6] = gamma1        # B3-A4

    # --- Trigonal warping gamma3 ---
    H_opp[:,0, 3] = v3 * pi_opp       # A1-B2
    H_opp[:,2, 5] = v3 * pi_opp       # A2-B3
    H_opp[:,4, 7] = v3 * pi_opp       # A3-B4

    # --- Electron-hole asymmetry gamma4 ---
    H_opp[:,0, 2] = -v4 * pi_dag_opp  # A1-A2
    H_opp[:,1, 3] = -v4 * pi_dag_opp  # B1-B2
    H_opp[:,2, 4] = -v4 * pi_dag_opp  # A2-A3
    H_opp[:,3, 5] = -v4 * pi_dag_opp  # B2-B3
    H_opp[:,4, 6] = -v4 * pi_dag_opp  # A3-A4
    H_opp[:,5, 7] = -v4 * pi_dag_opp  # B3-B4

    # --- Next-nearest-layer gamma2 ---
    # This is the key correction relative to your code:
    # gamma2 couples A1<->B3 and A2<->B4
    H_opp[:,0, 5] = gamma2        # A1-B3
    H_opp[:,2, 7] = gamma2        # A2-B4

    # Hermitian completion
    H_opp = (H_opp + torch.permute(torch.conj(H_opp),(0,2,1))) ### H + H^{*}.T

    H_opp[:,0, 0] = u1_t   # A1
    H_opp[:,1, 1] = u1_t   # B1
    H_opp[:,2, 2] = u2_t   # A2
    H_opp[:,3, 3] = u2_t   # B2
    H_opp[:,4, 4] = u3_t   # A3
    H_opp[:,5, 5] = u3_t   # B3
    H_opp[:,6, 6] = u4_t   # A4
    H_opp[:,7, 7] = u4_t   # B4

# PyTorch Batched Eigensolver
evals, evecs = torch.linalg.eigh(H)
evals_opp, evecs_opp = torch.linalg.eigh(H_opp)

E_v = evals[:, 3] ### 3 -- valence
E_c = evals[:, 4] ### 4 -- conduction 
E_v_minus = evals_opp[:, 3] ### 3 -- valence


# Gauge fixing: make last component of valence and first of conduction real at each k-point
U_v = evecs[:, :, 3] * torch.exp(-1j * torch.angle(evecs[:, 7, 3]))[:, None]
U_c = evecs[:, :, 4] * torch.exp(-1j * torch.angle(evecs[:, 0, 4]))[:, None]
U_v_minus = evecs_opp[:, :, 3] * torch.exp(-1j * torch.angle(evecs_opp[:, 7, 3]))[:, None]

# # Reverse order for minus valley
# E_v_minus = torch.flip(E_v, dims=[0])
# U_v_minus = torch.conj(torch.flip(U_v, dims=[0]))

# ==========================================================
# Vectorized BSE Construction
# ==========================================================
print("Constructing Coulomb Kernel on GPU...")
q_c = torch.sqrt(dk2 / np.pi)

# Broadcasting
q_vecs = K_vecs[:, None, :] - K_vecs[None, :, :]
q_mags = torch.norm(q_vecs, dim=2)

# Handle 1/q divergence
V_q = torch.where(q_mags != 0, (2 * np.pi * e2*torch.tanh(dd*q_mags) / eps) / q_mags, torch.zeros_like(q_mags))
V_q.fill_diagonal_(((2 * np.pi * e2 / eps) * (2.0 / (dd * q_c**2))) * torch.log(torch.cosh(q_c * dd)))


# Matrix mult in PyTorch is still @
L_cc = torch.conj(U_c) @ U_c.T
L_vv_intra = U_v @ torch.conj(U_v).T
L_vv_inter = U_v_minus @ torch.conj(U_v_minus).T

W_intra = V_q * L_cc * L_vv_intra * (dk2 / (4 * np.pi**2))
W_inter = V_q * L_cc * L_vv_inter * (dk2 / (4 * np.pi**2))

xi_intra = (E_c - E_v) / 2.0
xi_inter = (E_c - E_v_minus) / 2.0

H_BSE_intra = torch.diag(2 * xi_intra) - W_intra
H_BSE_inter = torch.diag(2 * xi_inter) - W_inter

H_BSE_intra = 0.5 * (H_BSE_intra + torch.conj(H_BSE_intra.T))
H_BSE_inter = 0.5 * (H_BSE_inter + torch.conj(H_BSE_inter.T))

print("Diagonalizing BSE on GPU...")
st = time.time()
evals_intra, evecs_intra = torch.linalg.eigh(H_BSE_intra)
evals_inter, evecs_inter = torch.linalg.eigh(H_BSE_inter)
e_end = time.time()

### ONLY select the first 10 eigen values ### 
evals_inter=evals_inter[0:10].to("cpu").numpy()
evals_intra=evals_intra[0:10].to("cpu").numpy()

evecs_inter = evecs_inter[:,0:10].to("cpu").numpy()
evecs_intra = evecs_intra[:,0:10].to("cpu").numpy()


print("Inter: ", evals_inter[0]*1e+3,  "Intra: ", evals_intra[0]*1e+3, "Elapsed time: ", e_end-st)
np.savez_compressed(
     filename,
     U_field=U,                         # Scalar: The parameter value
     eps=eps,
     spectrum_inter=evals_inter,
     spectrum_intra=evals_intra,
     evecs_inter=evecs_inter,
     evecs_intra=evecs_intra,
     K_vecs=K_vecs.to("cpu").numpy(),
     Nk=Nk,
     k_1d =k_1d.to("cpu").numpy(),
     valid=valid.to("cpu").numpy() 
)

# --- Optional: Angular momentum decomposition and plotting ---
def decompose_angular_momentum(A_cartesian, KX, KY, m_values=np.arange(-6, 7)):
    """
    Decompose wavefunction into angular momentum components (from import_data.ipynb)
    """
    N_r = 50
    N_theta = 120
    k_r = np.linspace(1e-5, np.max(np.abs(KX)), N_r)
    theta = np.linspace(0, 2 * np.pi, N_theta, endpoint=False)
    R_grid, Theta_grid = np.meshgrid(k_r, theta)
    KX_polar = R_grid * np.cos(Theta_grid)
    KY_polar = R_grid * np.sin(Theta_grid)
    points = np.vstack([KX.flatten(), KY.flatten()]).T
    A_real = griddata(points, np.real(A_cartesian), (KX_polar, KY_polar), method='cubic', fill_value=0.0)
    A_imag = griddata(points, np.imag(A_cartesian), (KX_polar, KY_polar), method='cubic', fill_value=0.0)
    A_polar = A_real + 1j * A_imag
    weights = []
    d_theta = theta[1] - theta[0]
    trapezoid_integral = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    for m in m_values:
        phase = np.exp(-1j * m * Theta_grid)
        R_m_k = np.sum(A_polar * phase, axis=0) * (d_theta / (2 * np.pi))
        weight_m = trapezoid_integral(np.abs(R_m_k) ** 2 * k_r, k_r)
        weights.append(weight_m)
    weights = np.array(weights)
    weights /= np.sum(weights)
    return m_values, weights

if show_plot:
    # Prepare k-grid and valid mask
    k_1d_np = k_1d.to("cpu").numpy()
    KX_np, KY_np = np.meshgrid(k_1d_np, k_1d_np)
    valid_np = valid.to("cpu").numpy()
    Nk2 = Nk * Nk
    # Reconstruct full grid for plotting
    intra_low1 = np.zeros(Nk2, dtype=complex)
    inter_low1 = np.zeros(Nk2, dtype=complex)
    intra_low1[valid_np] = evecs_intra[:, 0]
    inter_low1[valid_np] = evecs_inter[:, 0]
    # Decompose
    m_vals_intra, m_weights_intra = decompose_angular_momentum(intra_low1, KX_np, KY_np)
    m_vals_inter, m_weights_inter = decompose_angular_momentum(inter_low1, KX_np, KY_np)
    x = np.arange(len(m_vals_intra))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True)
    axes[0].bar(x, m_weights_inter, width=0.8, alpha=0.85, color="steelblue")
    axes[0].set_ylabel("Weight")
    axes[0].set_title("Ang Mom Decomposition (Inter)")
    axes[0].grid(True, alpha=0.3, axis="y")
    axes[1].bar(x, m_weights_intra, width=0.8, alpha=0.85, color="darkorange")
    axes[1].set_xlabel("Angular momentum quantum number m")
    axes[1].set_ylabel("Weight")
    axes[1].set_title("Ang Mom Decomposition (Intra)")
    axes[1].grid(True, alpha=0.3, axis="y")
    plt.xticks(x, m_vals_intra)
    plt.tight_layout()
    # Do not call plt.show() here; call it once at the end after both figures are created

    # --- Wavefunction plots (from import_data.ipynb) ---
    k_vecs = K_vecs.to("cpu").numpy()
    fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
    # Only plot valid points (matching k_vecs shape)
    inter_re = np.real(inter_low1[valid_np])
    inter_im = np.imag(inter_low1[valid_np])
    inter_abs2 = np.abs(inter_low1[valid_np])**2
    intra_re = np.real(intra_low1[valid_np])
    intra_im = np.imag(intra_low1[valid_np])
    intra_abs2 = np.abs(intra_low1[valid_np])**2
    # Inter (row 1)
    sc_i_re = axes2[0, 0].scatter(k_vecs[:, 0], k_vecs[:, 1], c=inter_re, cmap="viridis", s=50, alpha=0.7)
    axes2[0, 0].set_title("Inter: Real part")
    axes2[0, 0].set_ylabel("Ky (momentum space)")
    axes2[0, 0].grid(True, alpha=0.3)
    axes2[0, 0].set_aspect("equal", adjustable="box")
    cbar_i_re = plt.colorbar(sc_i_re, ax=axes2[0, 0])
    cbar_i_re.set_label("Re(evecs_inter[:, 0])")
    sc_i_im = axes2[0, 1].scatter(k_vecs[:, 0], k_vecs[:, 1], c=inter_im, cmap="viridis", s=50, alpha=0.7)
    axes2[0, 1].set_title("Inter: Imaginary part")
    axes2[0, 1].grid(True, alpha=0.3)
    axes2[0, 1].set_aspect("equal", adjustable="box")
    cbar_i_im = plt.colorbar(sc_i_im, ax=axes2[0, 1])
    cbar_i_im.set_label("Im(evecs_inter[:, 0])")
    sc_i_abs2 = axes2[0, 2].scatter(k_vecs[:, 0], k_vecs[:, 1], c=inter_abs2, cmap="viridis", s=50, alpha=0.7)
    axes2[0, 2].set_title("Inter: Magnitude squared")
    axes2[0, 2].grid(True, alpha=0.3)
    axes2[0, 2].set_aspect("equal", adjustable="box")
    cbar_i_abs2 = plt.colorbar(sc_i_abs2, ax=axes2[0, 2])
    cbar_i_abs2.set_label("|evecs_inter[:, 0]|²")
    # Intra (row 2)
    sc_a_re = axes2[1, 0].scatter(k_vecs[:, 0], k_vecs[:, 1], c=intra_re, cmap="viridis", s=50, alpha=0.7)
    axes2[1, 0].set_title("Intra: Real part")
    axes2[1, 0].set_xlabel("Kx (momentum space)")
    axes2[1, 0].set_ylabel("Ky (momentum space)")
    axes2[1, 0].grid(True, alpha=0.3)
    axes2[1, 0].set_aspect("equal", adjustable="box")
    cbar_a_re = plt.colorbar(sc_a_re, ax=axes2[1, 0])
    cbar_a_re.set_label("Re(evecs_intra[:, 0])")
    sc_a_im = axes2[1, 1].scatter(k_vecs[:, 0], k_vecs[:, 1], c=intra_im, cmap="viridis", s=50, alpha=0.7)
    axes2[1, 1].set_title("Intra: Imaginary part")
    axes2[1, 1].set_xlabel("Kx (momentum space)")
    axes2[1, 1].grid(True, alpha=0.3)
    axes2[1, 1].set_aspect("equal", adjustable="box")
    cbar_a_im = plt.colorbar(sc_a_im, ax=axes2[1, 1])
    cbar_a_im.set_label("Im(evecs_intra[:, 0])")
    sc_a_abs2 = axes2[1, 2].scatter(k_vecs[:, 0], k_vecs[:, 1], c=intra_abs2, cmap="viridis", s=50, alpha=0.7)
    axes2[1, 2].set_title("Intra: Magnitude squared")
    axes2[1, 2].set_xlabel("Kx (momentum space)")
    axes2[1, 2].grid(True, alpha=0.3)
    axes2[1, 2].set_aspect("equal", adjustable="box")
    cbar_a_abs2 = plt.colorbar(sc_a_abs2, ax=axes2[1, 2])
    cbar_a_abs2.set_label("|evecs_intra[:, 0]|²")
    # Use the correct variable names for the lowest eigenvalues
    suptitle_text1 = f"First eigenvector in K-space: Inter vs Intra\nInter-valley energy: {evals_inter[0].real:.6f} meV, Intra-valley energy: {evals_intra[0].real:.6f} meV"
    print("Plot 1 title:", suptitle_text1)
    fig.suptitle(suptitle_text1, fontsize=14, y=1.10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    # Add energy values above the second plot as well
    suptitle_text2 = f"Energies: Inter = {evals_inter[0].real:.6f} eV, Intra = {evals_intra[0].real:.6f} eV"
    print("Plot 2 title:", suptitle_text2)
    fig2.suptitle(suptitle_text2, fontsize=13, y=1.10)
    fig2.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()  # Show both figures at once