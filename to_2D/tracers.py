import numpy as np
import numba

# -----------------------------------------------------------------------------
# CIC deposit
# -----------------------------------------------------------------------------

@numba.njit(parallel=False, cache=True)
def _deposit_cic_array(fp, f, rp, x, y, dx, dy, nx, ny, n):
    idx = 1.0 / dx
    idy = 1.0 / dy
    x0 = x[0]
    y0 = y[0]
    for p in range(n):
        xlow = (rp[0, p] - x0) * idx
        ylow = (rp[1, p] - y0) * idy
        il = int(np.floor(xlow)) % nx
        jl = int(np.floor(ylow)) % ny
        ir = (il + 1) % nx
        jr = (jl + 1) % ny
        tx = xlow - np.floor(xlow)
        sx = 1.0 - tx
        ty = ylow - np.floor(ylow)
        sy = 1.0 - ty
        val = fp[p]
        f[il, jl] += sx * sy * val
        f[ir, jl] += tx * sy * val
        f[il, jr] += sx * ty * val
        f[ir, jr] += tx * ty * val


@numba.njit(parallel=False, cache=True)
def _deposit_cic_scalar(w, f, rp, x, y, dx, dy, nx, ny, n):
    idx = 1.0 / dx
    idy = 1.0 / dy
    x0 = x[0]
    y0 = y[0]
    for p in range(n):
        xlow = (rp[0, p] - x0) * idx
        ylow = (rp[1, p] - y0) * idy
        il = int(np.floor(xlow)) % nx
        jl = int(np.floor(ylow)) % ny
        ir = (il + 1) % nx
        jr = (jl + 1) % ny
        tx = xlow - np.floor(xlow)
        sx = 1.0 - tx
        ty = ylow - np.floor(ylow)
        sy = 1.0 - ty
        f[il, jl] += sx * sy * w
        f[ir, jl] += tx * sy * w
        f[il, jr] += sx * ty * w
        f[ir, jr] += tx * ty * w

def deposit_center_cic(fp, f, rp, x, y, dx, dy, nx, ny, n):
    """ Cloud-in-cell deposit: scatter particle values to cell-centred f[nx,ny] """
    if np.ndim(fp) == 0:
        _deposit_cic_scalar(float(fp), f, rp, x, y, dx, dy, nx, ny, n)
    else:
        _deposit_cic_array(fp, f, rp, x, y, dx, dy, nx, ny, n)

