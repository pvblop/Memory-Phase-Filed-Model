from numba import njit
import numpy as np
from RHS_eqs import compute_rhs, poisson_neumann_jacobi, solve_gradP_from_incompressibility
from operators import clamp_zero_boundary, check_current_rho
from tqdm import trange


@njit(cache=True, fastmath=True)
def rk4_step(
            # fields
            psi, px, py, qx, qy, P,
            # fields derivatives and others needed for compute_rhs
            gradPx, gradPy, 
            Ax, Ay, divA, rhsP, 
            Ptmp, tmp,
            lap_psi, lap_px, lap_py,
            Fx, Fy, divF,
            gx, gy,
            gradxpx, gradypx, gradxpy, gradypy,
            umx, umy,
            # parameters
            poisson_iters,
            rb, t, dt, dx, dy,
            lam_psi, D_psi, v0,
            lam_p, D_p, gamma,
            alpha, rq, mu,
            # k arrays
            k1_psi, k1_px, k1_py, k1_qx, k1_qy,
            k2_psi, k2_px, k2_py, k2_qx, k2_qy,
            k3_psi, k3_px, k3_py, k3_qx, k3_qy,
            k4_psi, k4_px, k4_py, k4_qx, k4_qy,
            # temp state arrays
            tmp_psi, tmp_px, tmp_py, tmp_qx, tmp_qy
):
    "Compute the Runge-Kutta 4th order step for the coupled PDE system on the file RHS_eqs.py. "
    "The k arrays are used to store the intermediate slopes, and the tmp arrays are used to store "
    "the intermediate states for k2, k3 and k4. The work arrays are used for computing the RHS "
    "via compute_rhs, which requires several auxiliary arrays for its internal computations "
    "(e.g. gradPx, gradPy, Ax, Ay, divA, rhsP, P, Ptmp, tmp)."

    ny, nx = psi.shape

    # pack arrays into the tuple structure expected by RHS_eqs.compute_rhs
    fields = (psi, px, py, qx, qy, rb)
    d_fields = (lap_psi, lap_px, lap_py)
    out_fields = (k1_psi, k1_px, k1_py, k1_qx, k1_qy)
    params = (
        lam_psi, D_psi, v0,
        lam_p, D_p, gamma,
        alpha, rq, mu, poisson_iters, dx, dy
    )
    aux_fields = (
        gradPx, gradPy, Ax, Ay, divA,
        Fx, Fy, divF, gx, gy,
        gradxpx, gradypx, gradxpy, gradypy,
        rhsP, P, Ptmp, tmp, umx, umy
    )

    # k1
    compute_rhs(fields, d_fields, out_fields, params, aux_fields, t)

    # tmp = y + dt/2*k1
    for j in range(ny):
        for i in range(nx):
            tmp_psi[j, i] = psi[j, i] + 0.5*dt*k1_psi[j, i]
            tmp_px[j, i]  = px[j, i]  + 0.5*dt*k1_px[j, i]
            tmp_py[j, i]  = py[j, i]  + 0.5*dt*k1_py[j, i]
            tmp_qx[j, i]  = qx[j, i]  + 0.5*dt*k1_qx[j, i]
            tmp_qy[j, i]  = qy[j, i]  + 0.5*dt*k1_qy[j, i]
    clamp_zero_boundary(tmp_px)
    clamp_zero_boundary(tmp_py)

    # k2
    fields = (tmp_psi, tmp_px, tmp_py, tmp_qx, tmp_qy, rb)
    # d_fields, params and aux_fields are unchanged from above
    out_fields = (k2_psi, k2_px, k2_py, k2_qx, k2_qy)
    compute_rhs(fields, d_fields, out_fields, params, aux_fields, t + 0.5*dt)

    # tmp = y + dt/2*k2
    for j in range(ny):
        for i in range(nx):
            tmp_psi[j, i] = psi[j, i] + 0.5*dt*k2_psi[j, i]
            tmp_px[j, i]  = px[j, i]  + 0.5*dt*k2_px[j, i]
            tmp_py[j, i]  = py[j, i]  + 0.5*dt*k2_py[j, i]
            tmp_qx[j, i]  = qx[j, i]  + 0.5*dt*k2_qx[j, i]
            tmp_qy[j, i]  = qy[j, i]  + 0.5*dt*k2_qy[j, i]
    clamp_zero_boundary(tmp_px)
    clamp_zero_boundary(tmp_py)

    # k3
    fields = (tmp_psi, tmp_px, tmp_py, tmp_qx, tmp_qy, rb)
    out_fields = (k3_psi, k3_px, k3_py, k3_qx, k3_qy)
    compute_rhs(fields, d_fields, out_fields, params, aux_fields, t + 0.5*dt)

    # tmp = y + dt*k3
    for j in range(ny):
        for i in range(nx):
            tmp_psi[j, i] = psi[j, i] + dt*k3_psi[j, i]
            tmp_px[j, i]  = px[j, i]  + dt*k3_px[j, i]
            tmp_py[j, i]  = py[j, i]  + dt*k3_py[j, i]
            tmp_qx[j, i]  = qx[j, i]  + dt*k3_qx[j, i]
            tmp_qy[j, i]  = qy[j, i]  + dt*k3_qy[j, i]
    clamp_zero_boundary(tmp_px)
    clamp_zero_boundary(tmp_py)

    # k4
    fields = (tmp_psi, tmp_px, tmp_py, tmp_qx, tmp_qy, rb)
    out_fields = (k4_psi, k4_px, k4_py, k4_qx, k4_qy)
    compute_rhs(fields, d_fields, out_fields, params, aux_fields, t + dt)

    # y_{n+1} = y_n + dt/6*(k1 + 2k2 + 2k3 + k4)
    for j in range(ny):
        for i in range(nx):
            psi[j, i] += (dt/6.0) * (k1_psi[j, i] + 2.0*k2_psi[j, i] + 2.0*k3_psi[j, i] + k4_psi[j, i])
            px[j, i]  += (dt/6.0) * (k1_px[j, i]  + 2.0*k2_px[j, i]  + 2.0*k3_px[j, i]  + k4_px[j, i])
            py[j, i]  += (dt/6.0) * (k1_py[j, i]  + 2.0*k2_py[j, i]  + 2.0*k3_py[j, i]  + k4_py[j, i])
            qx[j, i]  += (dt/6.0) * (k1_qx[j, i]  + 2.0*k2_qx[j, i]  + 2.0*k3_qx[j, i]  + k4_qx[j, i])
            qy[j, i]  += (dt/6.0) * (k1_qy[j, i]  + 2.0*k2_qy[j, i]  + 2.0*k3_qy[j, i]  + k4_qy[j, i])

    clamp_zero_boundary(px)
    clamp_zero_boundary(py)

    # compute pressure after the iteration 
    solve_gradP_from_incompressibility(
        psi, px, py, gradPx, gradPy, Ax, Ay, divA, rhsP, P, Ptmp, tmp,
        dx, dy, v0, mu, poisson_iters
    )



def simulate_rk4_numba(
    psi0, px0, py0, qx0, qy0,
    rb, Lx, Ly, T, dt, save_every,
    params
):
    lam_psi, D_psi, v0, lam_p, D_p, gamma, alpha, rq, mu, poisson_iters = params

    psi = psi0.copy()
    px  = px0.copy()
    py  = py0.copy()
    qx  = qx0.copy()
    qy  = qy0.copy()

    Ny, Nx = psi.shape
    dx = Lx / Nx
    dy = Ly / Ny

    nsteps = int(np.round(T / dt))
    nsaved = nsteps // save_every + 1

    # output arrays
    out_t  = np.empty(nsaved, dtype=np.float64)
    out_psi = np.empty((nsaved, Ny, Nx), dtype=np.float64)
    out_px  = np.empty((nsaved, Ny, Nx), dtype=np.float64)
    out_py  = np.empty((nsaved, Ny, Nx), dtype=np.float64)
    out_qx  = np.empty((nsaved, Ny, Nx), dtype=np.float64)
    out_qy  = np.empty((nsaved, Ny, Nx), dtype=np.float64)
    out_P = np.empty((nsaved, Ny, Nx), dtype=np.float64)
    out_gradPx = np.empty((nsaved, Ny, Nx), dtype=np.float64)
    out_gradPy = np.empty((nsaved, Ny, Nx), dtype=np.float64)

    # preallocate k and temp/work arrays
    def zeros():
        return np.zeros((Ny, Nx), dtype=np.float64)

    k1_psi,k1_px,k1_py,k1_qx,k1_qy = zeros(),zeros(),zeros(),zeros(),zeros()
    k2_psi,k2_px,k2_py,k2_qx,k2_qy = zeros(),zeros(),zeros(),zeros(),zeros()
    k3_psi,k3_px,k3_py,k3_qx,k3_qy = zeros(),zeros(),zeros(),zeros(),zeros()
    k4_psi,k4_px,k4_py,k4_qx,k4_qy = zeros(),zeros(),zeros(),zeros(),zeros()

    tmp_psi,tmp_px,tmp_py,tmp_qx,tmp_qy = zeros(),zeros(),zeros(),zeros(),zeros()

    lap_psi, lap_px, lap_py = zeros(), zeros(), zeros()
    Fx, Fy, divF = zeros(), zeros(), zeros()
    gx, gy = zeros(), zeros()   # gx used as qnorm temp inside compute_rhs

    P    = zeros()
    Ptmp = zeros()
    rhsP = zeros()
    Ax   = zeros()
    Ay   = zeros()
    divA = zeros()
    tmp  = zeros()
    gradPx = zeros()
    gradPy = zeros()
    gradxpx = zeros()
    gradypy = zeros()
    gradxpy = zeros()
    gradypx = zeros()
    umx = zeros()
    umy = zeros()

    # save initial
    s = 0
    out_t[s] = 0.0
    out_psi[s] = psi
    out_px[s]  = px
    out_py[s]  = py
    out_qx[s]  = qx
    out_qy[s]  = qy
    out_P[s] = P
    out_gradPx[s] = gradPx
    out_gradPy[s] = gradPy

    t = 0.0
    for n in trange(1, nsteps + 1):
        rk4_step(
            # fields
            psi, px, py, qx, qy, P,
            # fields derivatives and others needed for compute_rhs
            gradPx, gradPy, 
            Ax, Ay, divA, rhsP, 
            Ptmp, tmp,
            lap_psi, lap_px, lap_py,
            Fx, Fy, divF,
            gx, gy,
            gradxpx, gradypx, gradxpy, gradypy,
            umx, umy,
            # parameters
            poisson_iters,
            rb, t, dt, dx, dy,
            lam_psi, D_psi, v0,
            lam_p, D_p, gamma,
            alpha, rq, mu,
            # k arrays
            k1_psi, k1_px, k1_py, k1_qx, k1_qy,
            k2_psi, k2_px, k2_py, k2_qx, k2_qy,
            k3_psi, k3_px, k3_py, k3_qx, k3_qy,
            k4_psi, k4_px, k4_py, k4_qx, k4_qy,
            # temp state arrays
            tmp_psi, tmp_px, tmp_py, tmp_qx, tmp_qy
        )
        t += dt

        if n % save_every == 0:
            s += 1
            out_t[s] = t
            out_psi[s] = psi
            out_px[s]  = px
            out_py[s]  = py
            out_qx[s]  = qx
            out_qy[s]  = qy
            out_P[s] = P
            out_gradPx[s] = gradPx
            out_gradPy[s] = gradPy

            divJrho = check_current_rho(psi, px, py, gradPx, gradPy, v0, mu, dx, dy)
            max_divJrho = np.max(np.abs(divJrho))
            print(max_divJrho)

    return out_t, out_psi, out_px, out_py, out_qx, out_qy, out_P, out_gradPx, out_gradPy