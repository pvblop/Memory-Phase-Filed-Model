import numpy as np
from numba import njit
from operators import *
from scipy.fft import dctn, idctn

def poisson_neumann_dct(rhsP, dx, dy):
    ny, nx = rhsP.shape
    rhsP = rhsP - np.mean(rhsP)  # ensure solvability

    rhs_hat = dctn(rhsP, type=2, norm='ortho')

    kx = np.arange(nx)
    ky = np.arange(ny)

    lam_x = (2.0*np.cos(np.pi*kx/nx) - 2.0)/dx**2
    lam_y = (2.0*np.cos(np.pi*ky/ny) - 2.0)/dy**2
    denom = lam_y[:, None] + lam_x[None, :]

    P_hat = np.zeros_like(rhs_hat)
    mask = denom != 0.0
    P_hat[mask] = rhs_hat[mask] / denom[mask]
    P_hat[0, 0] = 0.0

    P = idctn(P_hat, type=2, norm='ortho')
    P -= np.mean(P)


@njit(cache=True, fastmath=True)
def compute_rhsP(
    psi, px, py, # outputs
    # work arrays (preallocated)
    Ax, Ay, divA, rhsP, P, Ptmp, tmp,
    dx, dy, v0, mu, poisson_iters
):
    ny, nx = psi.shape

    # A = v0 * m * p, with m = rho0*(1+psi)/2
    for j in range(ny):
        for i in range(nx):
            m = 0.5 * (1.0 + psi[j, i])
            Ax[j, i] = v0 * m * px[j, i]
            Ay[j, i] = v0 * m * py[j, i]

    # divA
    gradx_neumann(Ax, divA, dx)    # divA = dAx/dx
    grady_neumann(Ay, tmp, dy)     # tmp  = dAy/dy
    for j in range(ny): # sum both components
        for i in range(nx):
            divA[j, i] += tmp[j, i]

    # rhsP = -(1/mu) divA
    inv = -1.0 / (mu)
    for j in range(ny):
        for i in range(nx):
            rhsP[j, i] = inv * divA[j, i]

    # Neumann solvability
    subtract_mean(rhsP)




@njit(cache=True, fastmath=True)
def poisson_neumann_jacobi(P, rhs, Ptmp, dx, dy, niter):
    """
    Solve Lap(P) = rhs with Neumann BC via clamped indexing.
    Gauge: enforce mean(P)=0 each iteration.
    """
    ny, nx = P.shape
    idx2 = 1.0 / (dx * dx)
    idy2 = 1.0 / (dy * dy)
    denom = 2.0 * (idx2 + idy2)

    for _ in range(niter):
        for j in range(ny):
            jm = clamp(j - 1, 0, ny - 1)
            jp = clamp(j + 1, 0, ny - 1)
            for i in range(nx):
                im = clamp(i - 1, 0, nx - 1)
                ip = clamp(i + 1, 0, nx - 1)
                nb = (P[j, ip] + P[j, im]) * idx2 + (P[jp, i] + P[jm, i]) * idy2
                Ptmp[j, i] = (nb - rhs[j, i]) / denom

        for j in range(ny):
            for i in range(nx):
                P[j, i] = Ptmp[j, i]

        subtract_mean(P)


@njit(cache=True)
def poisson_neumann_rb_sor(P, tmp, rhs, dx, dy, niter, omega=1.8, tol=1e-6, check_every=10):
    ny, nx = P.shape
    idx2 = 1.0 / (dx * dx)
    idy2 = 1.0 / (dy * dy)
    denom = 2.0 * (idx2 + idy2)

    rhs_scale = np.max(np.abs(rhs))
    if rhs_scale < 1e-10:
        rhs_scale = 1e-10

    for it in range(niter):
        # red-black sweep
        for color in (0, 1):
            for j in range(ny):
                jm = clamp(j - 1, 0, ny - 1)
                jp = clamp(j + 1, 0, ny - 1)
                for i in range(nx):
                    if ((i + j) & 1) == color:
                        im = clamp(i - 1, 0, nx - 1)
                        ip = clamp(i + 1, 0, nx - 1)

                        Pgs = ((P[j, ip] + P[j, im]) * idx2 +
                               (P[jp, i] + P[jm, i]) * idy2 -
                               rhs[j, i]) / denom

                        P[j, i] = (1.0 - omega) * P[j, i] + omega * Pgs

        # fix gauge
        subtract_mean(P)

        # check convergence only sometimes
        if it % check_every == 0:
            laplacian_neumann(P, tmp, dx, dy)
            res = rhs - tmp
            dif = np.max(np.abs(res)) / rhs_scale
            if dif < tol:
                break



@njit(cache=True, fastmath=True)
def solve_gradP_from_incompressibility(
    psi, px, py,
    gradPx, gradPy,   # outputs
    # work arrays (preallocated)
    Ax, Ay, divA, rhsP, P, Ptmp, tmp,
    dx, dy, v0, mu, poisson_iters
):
    ny, nx = psi.shape

    # A = v0 * m * p, with m = rho0*(1+psi)/2
    for j in range(ny):
        for i in range(nx):
            m = 0.5 * (1.0 + psi[j, i])
            Ax[j, i] = v0 * m * px[j, i]
            Ay[j, i] = v0 * m * py[j, i]

    # divA
    gradx_neumann(Ax, divA, dx)    # divA = dAx/dx
    grady_neumann(Ay, tmp, dy)     # tmp  = dAy/dy
    for j in range(ny): # sum both components
        for i in range(nx):
            divA[j, i] += tmp[j, i]

    # rhsP = -(1/mu) divA
    inv = -1.0 / (mu)
    for j in range(ny):
        for i in range(nx):
            rhsP[j, i] = inv * divA[j, i]

    # Neumann solvability
    subtract_mean(rhsP)

    # Solve Poisson
    poisson_neumann_rb_sor(P, tmp, rhsP, dx, dy, poisson_iters, omega=1.8)

    # gradP
    gradx_neumann(P, gradPx, dx)
    grady_neumann(P, gradPy, dy)


# signature: compute_rhs(fields, d_fields, out_fields, params, aux_fields, t)
#   * fields      = (psi, px, py, qx, qy, rb)
#   * d_fields    = (lap_psi, lap_px, lap_py, div_p)
#   * out_fields  = (out_psi, out_px, out_py, out_qx, out_qy)
#   * params      = (lam_psi, D_psi, v0, lam_p, a, b, D_p, gamma,
#                    alpha, rq, mu, poisson_iters, dx, dy)
#   * aux_fields  = (gradPx, gradPy, Ax, Ay, divA,
#                    Fx, Fy, divF, gx, gy, rhsP, P, Ptmp, tmp)
#   * t_          = current time


@njit(cache=True, fastmath=True)
def compute_rhs(fields, d_fields, out_fields, params, aux_fields, t_):

    psi_, px_, py_, qx_, qy_, rb = fields
    lap_psi, lap_px, lap_py = d_fields
    out_psi, out_px, out_py, out_qx, out_qy = out_fields
    lam_psi, D_psi, v0, lam_p, D_p, gamma, alpha, rq, mu, poisson_iters, dx, dy = params

    gradPx, gradPy, Ax, Ay, divA, Fx, Fy, divF, gx, gy, gradxpx, gradypx, gradxpy, gradypy, rhsP, P, Ptmp, tmp, umx, umy = aux_fields

    ny, nx = psi_.shape

    # q norm
    for j in range(ny):
        for i in range(nx):
            # reuse gx as qnorm temporarily
            gx[j, i] = np.sqrt(qx_[j, i]*qx_[j, i] + qy_[j, i]*qy_[j, i])

    #################################################################
    ### SOlVE FOR GRADIENT OF P FROM INCOMPRESSIBILITY CONSTRAINT ###
    #################################################################

    solve_gradP_from_incompressibility(
        psi_, px_, py_,
        gradPx, gradPy,
        Ax, Ay, divA, rhsP, P, Ptmp, tmp,
        dx, dy, v0, mu, poisson_iters
    )

    #################################################
    ### COMPUTE FLUXES Y OTHER FIELDS DERIVATIVES ###
    #################################################

    # ψ-flux: Jψ = (v0/2)(1+ψ)p + μ ψ ∇P   (and diffusion handled separately via laplacian term)
    for j in range(ny):
        for i in range(nx):
            adv_pref = 0.5 * v0 * (1.0 + psi_[j, i])
            Fx[j, i] = adv_pref * px_[j, i] + mu * psi_[j, i] * gradPx[j, i]
            Fy[j, i] = adv_pref * py_[j, i] + mu * psi_[j, i] * gradPy[j, i]

    # div(F)
    gradx_neumann(Fx, divF, dx)     # divF = dFx/dx
    grady_neumann(Fy, gy, dy)       # gy = dFy/dy
    for j in range(ny):
        for i in range(nx):
            divF[j, i] = divF[j, i] + gy[j, i]


    # gradients of p
    gradx_neumann(py_, gradxpy, dx)
    grady_neumann(px_, gradypx, dy)
    gradx_neumann(px_, gradxpx, dx)
    grady_neumann(py_, gradypy, dy) 

    # laplacians
    laplacian_neumann(psi_, lap_psi, dx, dy)
    laplacian_neumann(px_,  lap_px,  dx, dy)
    laplacian_neumann(py_,  lap_py,  dx, dy)

    ###############################
    ### COMPUTE RHS OF THE PDES ###
    ###############################

    # dpsi
    for j in range(ny):
        for i in range(nx):
            qnorm = gx[j, i]
            term_reac = psi_[j, i] * (psi_[j, i]*psi_[j, i] - 1.0) - (rb[j, i] + rq * qnorm) * (1.0 - psi_[j, i])
            out_psi[j, i] = -divF[j, i] + D_psi * lap_psi[j, i] - lam_psi * term_reac

    # m velocity for advection of p
    for j in range(ny):
        for i in range(nx):
            umx[j, i] = 0.5 * v0 * px_[j, i] + mu * gradPx[j, i]
            umy[j, i] = 0.5 * v0 * py_[j, i] + mu * gradPy[j, i]
            
    # dp (component-wise, coupled to q component)
    for j in range(ny):
        for i in range(nx):
            out_px[j, i] = -lam_p * (px_[j, i] * (px_[j, i] ** 2 + py_[j, i] ** 2 - 1) + 2.0*gamma*px_[j, i] - gamma*qx_[j, i]) + D_p*lap_px[j, i] - (umx[j, i]*gradxpx[j, i] + umy[j, i]*gradypx[j, i])
            out_py[j, i] = -lam_p * (py_[j, i] * (px_[j, i] ** 2 + py_[j, i] ** 2 - 1) + 2.0*gamma*py_[j, i] - gamma*qy_[j, i]) + D_p*lap_py[j, i] - (umx[j, i]*gradxpy[j, i] + umy[j, i]*gradypy[j, i])
    # enforce Dirichlet dp=0 at boundary (so p stays clamped to 0)
    clamp_zero_boundary(out_px)
    clamp_zero_boundary(out_py)

    # dq
    for j in range(ny):
        for i in range(nx):
            qnorm = gx[j, i]
            factor = alpha * (1.0 + psi_[j, i]) * 0.5 * (1.0 - qnorm)
            out_qx[j, i] = factor * px_[j, i]
            out_qy[j, i] = factor * py_[j, i]
