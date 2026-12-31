import sys
import numpy as np
from datetime import datetime
from scipy.optimize import least_squares
import bimax_fitter
import astropy.constants as c
import astropy.units as u
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt; plt.ion()
from scipy.signal import find_peaks

from load_span_data import spandata
import plotter

def fit_bimaxwellian(vgrid, bhat, f_obs, countmask, p0, bounds, bimax_function, fit_log=True, back_beam_penalty=0.0, alpha=0.0, over_penalty=0.0):
    """
    Fits a 1D bi-Maxwellian using Trust Region Reflective optimization.
    
    Parameters:
    - v: 1D velocity array
    - f_obs: 1D phase-space density array
    - p0: Initial guess [n1, u1, w1, n2, u2, w2]
    - bounds: Tuple of (lower_bounds, upper_bounds)
    - fit_log: Fit in log10 space to weight the tail equally with the core
    """
    # Filter out non-positive values if fitting in log space
    mask = np.isfinite(f_obs) & (f_obs > 0) & countmask
    vxgrid = vgrid[0][mask]
    vygrid = vgrid[1][mask]
    vzgrid = vgrid[2][mask]

    # normalizing if we fit in linear space
    fmax = np.max(f_obs[mask])

    if fit_log:
        # converting from s^3 / cm^6 to s^3 / cm^3 / km^3 to keep same convention as model
        y_target = np.log10(f_obs[mask])
    else:
        y_target = f_obs[mask] / fmax

    if back_beam_penalty > 0 or over_penalty > 0:
        # Reference frame from initial core parameters
        _, vxc, vyc, vzc, wparc, wperpc = p0[:6]

        upara = ((vxgrid - vxc) * bhat[0] + (vygrid - vyc) * bhat[1] + (vzgrid - vzc) * bhat[2])

        # # making the mask for the portion behind 0.5 wpara of the core (in the direction opp to the beam)
        # back_beam_mask = upara > 0.5 * wparc
        # # constructing to penallize over estimation of model on the side of the beam
        # beam_side_mask = upara < -wparc

        # using beam drift sign to find which side of core should be masked and constrained
        beam_sign = np.sign(p0[7])
        # constructing to penallize over estimation of model on the side of the beam
        back_beam_mask = beam_sign * upara < -0.5 * wparc
        # constructing to penallize over estimation of model on the side of the beam
        beam_side_mask = beam_sign * upara > wparc

    weights = (f_obs[mask] / fmax)**(alpha / 2)
    
    def residuals(params):
        f_model = bimax_function(bhat, [vxgrid, vygrid, vzgrid], params)

        if fit_log:
            log_model = np.log10(np.maximum(f_model, 1e-30))
            res = weights * (log_model - y_target)

            if back_beam_penalty > 0:
                f_core = bimax_fitter.one_component_bimax(bhat, [vxgrid, vygrid, vzgrid], params[:6])

                log_core = np.log10(np.maximum(f_core, 1e-30))

                res_back = weights[back_beam_mask] * (log_model[back_beam_mask] - log_core[back_beam_mask])
                res = np.concatenate([res, np.sqrt(back_beam_penalty) * res_back])

            if over_penalty > 0:
                res_over = np.maximum(log_model[beam_side_mask] - y_target[beam_side_mask], 0.0)
                res = np.concatenate([res, np.sqrt(over_penalty) * res_over])

            return res

        else:
            return f_model / fmax - y_target

    result = least_squares(
        residuals,
        x0=p0,
        bounds=bounds,
        method='trf',
        loss='soft_l1' if fit_log else 'linear',   # Reduces sensitivity to outliers/counting noise
        f_scale=0.1,      # Residual threshold between linear and L1 behavior
        x_scale='jac',
        ftol=1e-10,
        xtol=1e-10
    )
    return result


def initialize_beam(vgrid, bhat, f_obs, core_params, shoulder_side='auto', bin_width=0.25, countmask=None):

    ncore, vxcore, vycore, vzcore, wpara, wperp = core_params

    bhat = np.asarray(bhat, dtype=float)
    bhat /= np.linalg.norm(bhat)

    if shoulder_side == 'auto':
        vcore = np.array([vxcore, vycore, vzcore])

        shoulder_side = (
            'higher' if np.dot(vcore, bhat) > 0
            else 'lower'
        )

    if shoulder_side == 'higher':
        beam_sign = 1
    else: beam_sign = -1

    print("Beam search direction:", shoulder_side)

    # --------------------------------------------------
    # 1. Transform into the fitted core rest frame
    # --------------------------------------------------

    ux = vgrid[0] - vxcore
    uy = vgrid[1] - vycore
    uz = vgrid[2] - vzcore

    upara = ux*bhat[0] + uy*bhat[1] + uz*bhat[2]

    uperp = np.sqrt(np.maximum(
        ux**2 + uy**2 + uz**2 - upara**2, 0.0
    ))

    # Normalize parallel velocity
    xi = upara / wpara

    # --------------------------------------------------
    # 2. Reconstruct the fitted core
    # --------------------------------------------------

    f_core = bimax_fitter.one_component_bimax(
        bhat, vgrid, core_params
    )

    f_excess = np.maximum(f_obs - f_core, 0.0)

    base_mask = (np.isfinite(f_obs) & np.isfinite(xi) & np.isfinite(uperp) & (f_obs > 0))

    if countmask is not None: base_mask = base_mask & countmask

    # adaptively slowly expanding the vperp limit
    for perp_factor in [1.0, 1.5, 2.0, 2.5]:

        mask = base_mask & (uperp < perp_factor * wperp)

        # Select measurements close to the symmetry axis
        beam_mask = mask & (beam_sign * xi > 1.0)

        # Number of populated velocity bins
        n_bins = np.unique(np.floor(xi[mask] / bin_width)).size

        n_beam_bins = np.unique(np.floor(xi[beam_mask] / bin_width)).size

        print(f"Perp cutoff: {perp_factor}, "
              f"Total points: {np.sum(mask)}, "
              f"Total bins: {n_bins}, "
              f"Beam-side bins: {n_beam_bins}")

        if (np.sum(mask) >= 10 and n_bins >= 5 and n_beam_bins >= 3): break

    if (np.sum(mask) < 10 or n_bins < 5 or n_beam_bins < 3):
        print("Insufficient velocity coverage for beam detection.")
        return None

    x = xi[mask]
    f = f_obs[mask]
    f_res = f_excess[mask]

    # --------------------------------------------------
    # 3. Construct the 1D parallel VDF profile
    # --------------------------------------------------

    edges = np.arange(np.floor(np.min(x) / bin_width), np.floor(np.max(x) / bin_width) + 2) * bin_width

    centers = (edges[:-1] + edges[1:]) / 2

    profile = np.full(len(centers), np.nan)
    excess_profile = np.full(len(centers), np.nan)

    for i in range(len(centers)):

        local = (x >= edges[i]) & (x < edges[i+1])

        if np.any(local):

            profile[i] = np.max(f[local])
            excess_profile[i] = np.max(f_res[local])

    valid = np.isfinite(profile)

    if np.sum(valid) < 5:
        return None

    # Normalize before taking logarithm
    fmax = np.max(profile[valid])

    log_profile = np.log10(
        profile[valid] / fmax
    )

    # Interpolate missing bins for smoothing
    log_profile = np.interp(
        centers, centers[valid], log_profile
    )

    smooth = gaussian_filter1d(log_profile, sigma=2)

    # --------------------------------------------------
    # 4. Calculate curvature and shoulder score
    # --------------------------------------------------

    grad = np.gradient(smooth, centers)
    curv = np.gradient(grad, centers)

    m1 = valid & (beam_sign * centers > 1.0)
    m2 = m1 & (excess_profile > 0.2 * profile)
    m3 = m2 & (curv > 0)

    # print("Valid negative-side bins:", np.sum(m1))
    # print("Bins with sufficient excess:", np.sum(m2))
    # print("Bins with positive curvature:", np.sum(m3))

    candidate = (
        (np.abs(centers) > 1.0)
        & (curv > 0)
        & valid
        & (excess_profile > 0.2 * profile)
    )

    if shoulder_side == 'higher':
        candidate &= centers > 0

    elif shoulder_side == 'lower':
        candidate &= centers < 0

    # Fallback: find a peak in the core-subtracted VDF
    score = np.full_like(centers, -np.inf)

    # First, search for peaks in the excess VDF
    idx = np.flatnonzero(valid)

    peaks, props = find_peaks(excess_profile[idx],prominence=0)

    peak_idx = idx[peaks]

    keep = ((beam_sign * centers[peak_idx] > 1.0) & (excess_profile[peak_idx] > 0.2 * profile[peak_idx]))

    if np.any(keep):

        peak_idx = peak_idx[keep]
        prominence = props['prominences'][keep]

        beam_idx = peak_idx[np.argmax(prominence)]

        score = np.full_like(centers, -np.inf)
        score[peak_idx] = prominence

        print("Beam identified from residual peak.")

    elif np.any(candidate):

        # Fall back to curvature-based detection
        score = smooth + 2.0 * curv
        score[~candidate] = -np.inf

        beam_idx = np.argmax(score)

        print("Beam identified from curvature.")

    else:

        print("No supported beam candidate.")
        return None      

    beam_idx = np.argmax(score)

    # score = smooth + 2.0 * curv
    # score[~candidate] = -np.inf

    # beam_idx = np.argmax(score)

    # --------------------------------------------------
    # 5. Estimate beam initial parameters
    # --------------------------------------------------

    vdrift_beam = centers[beam_idx] * wpara

    # Conservative initial thermal speeds
    wpara_beam = 0.75 * wpara
    wperp_beam = wperp

    # Core maximum VDF
    A_core = ncore / (
        np.pi**1.5 * wpara * wperp**2
    )

    # Estimate beam amplitude from the excess VDF
    A_beam = excess_profile[beam_idx]

    # Convert peak amplitude ratio to density ratio
    nbeam_ncore_ratio = (
        (A_beam / A_core)
        * (wpara_beam / wpara)
        * (wperp_beam / wperp)**2
    )

    nbeam_ncore_ratio = np.clip(
        nbeam_ncore_ratio, 1e-5, 0.5
    )

    beam_params = np.array([
        nbeam_ncore_ratio,
        vdrift_beam,
        wpara_beam,
        wperp_beam
    ])

    # Return initial parameters and diagnostics
    return {
        'beam_params': beam_params,
        'centers': centers,
        'profile': profile,
        'smooth': smooth,
        'curvature': curv,
        'score': score,
        'beam_idx': beam_idx,
        'beam_sign': beam_sign,
        'excess_profile': excess_profile
    }

def get_beam_bounds(beam_params, core_params):

    _, _, _, _, wpara, wperp = core_params

    ratio, drift, wbpara, wbperp = beam_params

    drift_lower = drift - wpara
    drift_upper = drift + wpara

    # Preserve the detected direction of differential drift
    if drift > 0:
        drift_lower = max(drift_lower, 0.25*wpara)
    else:
        drift_upper = min(drift_upper, -0.25*wpara)

    lower_beam = [0, drift_lower, 0.1*wpara, 0.1*wperp]
    upper_beam = [1.0, drift_upper, 2.0*wpara, 2.0*wperp]

    return lower_beam, upper_beam


def fit_at_time(L2_data, L3_data, tidx):
    # extracting the grids
    m_p, q_p = 0.010438870, 1    # eV/c^2 where c = 299792 km/s
    velocity = np.sqrt(2 * q_p * L2_data['energy'].data[tidx] / m_p)
    theta = L2_data['theta'].data[tidx]
    phi = L2_data['phi'].data[tidx]

    # making the cartesian velocity
    vx = velocity * np.cos(np.radians(theta)) * np.cos(np.radians(phi))
    vy = velocity * np.cos(np.radians(theta)) * np.sin(np.radians(phi))
    vz = velocity * np.sin(np.radians(theta))

    vgrid = np.array([vx, vy, vz])

    # extracting the magnetic field unit vector
    b = L3_data['MAGF_INST'].data[tidx]
    bhat = b / np.linalg.norm(b)

    # extracting the vdf
    f_obs = L2_data['vdf'].data[tidx] * 1e15

    # making the count mask based on a threshold
    countmask = L2_data['counts'].data[tidx] > 1

    # initial params 
    n0 = L3_data['DENS'].data[tidx]
    vx0, vy0, vz0 =  L3_data['VEL_INST'].data[tidx]
    w0 =  np.sqrt(2 * L3_data['TEMP'].data[tidx] / m_p)
    p0 = np.array([n0, vx0, vy0, vz0, w0, w0])

    lower = [0, -1000, -1000, -1000, 0, 0]
    upper = [n0 * 100, 1000, 1000, 1000, 1000, 1000]

    bounds = (lower, upper)

    # fitting the bimax in linear space to get just the core
    bimax_params_coreonly = fit_bimaxwellian(vgrid, bhat, f_obs, countmask, p0, bounds, bimax_fitter.one_component_bimax, fit_log=False)

    # getting the core params from the single component fit
    core_params = bimax_params_coreonly.x

    beam_init = initialize_beam(vgrid, bhat, f_obs, core_params, shoulder_side='auto', countmask=countmask)

    result_two = None

    # if a valid beam is found
    if beam_init is not None:
        # preventing the core from changing too much by restrcting its bounds
        nc, vxc, vyc, vzc, wparc, wperpc = core_params
        dv = 0.2 * min(wparc, wperpc)
        # restrictive bounds
        lower_core = [0.98 * nc, vxc - dv, vyc - dv, vzc - dv, 0.8 * wparc, 0.8 * wperpc]
        upper_core = [1.02 * nc, vxc + dv, vyc + dv, vzc + dv, 1.2 * wparc, 1.2 * wperpc]

        # lower_two = np.concatenate([lower_core, lower_beam])
        # upper_two = np.concatenate([upper_core, upper_beam])

        # # obtaining the two component fit
        # result_two = fit_bimaxwellian(vgrid, bhat, f_obs, countmask, p0_two, (lower_two, upper_two), bimax_fitter.two_component_bimax,
        #                               fit_log=True, back_beam_penalty=1.0, alpha=0.5)

        centers = beam_init['centers']
        profile = beam_init['profile']
        excess = beam_init['excess_profile']

        # using the beam direction (from u dot b sign) to determine the starting direction of beam initialization
        beam_sign = beam_init['beam_sign']
        candidates = (np.isfinite(profile) & (beam_sign * centers > 1.0) & (excess > 0.2 * profile))

        A_core = nc / (np.pi**1.5 * wparc * wperpc**2)

        best_result = None
        best_cost = np.inf

        for i in np.flatnonzero(candidates):
            bp = beam_init['beam_params'].copy()

            # Trial beam location
            bp[1] = centers[i] * wparc

            # Corresponding initial beam density ratio
            bp[0] = np.clip((excess[i] / A_core) * (bp[2] / wparc) * (bp[3] / wperpc)**2, 1e-5, 0.5)

            lb, ub = get_beam_bounds(bp, core_params)

            p0_two = np.concatenate([core_params, bp])

            lower_two = np.concatenate([lower_core, lb])
            upper_two = np.concatenate([upper_core, ub])

            result = fit_bimaxwellian(vgrid, bhat, f_obs, countmask, p0_two, (lower_two, upper_two),
                                      bimax_fitter.two_component_bimax, fit_log=True, back_beam_penalty=1.0, alpha=0.5, over_penalty=1.0)

            # print(f"Initial drift: {bp[1]:.1f}, "
            #       f"Final drift: {result.x[7]:.1f}, "
            #       f"Cost: {result.cost:.5f}")

            if result.success and result.cost < best_cost:
                best_cost = result.cost
                best_result = result
                best_beam_params = bp.copy()

        result_two = best_result

        # computing the temperature anisotropy and rejecting two component fit if it is larger than 9
        Tani = (result_two.x[9] / result_two.x[8])**2
        if Tani > 9: 
            result_two = None
            print("Beam too anisotropic, hence rejected.")

    else:
        print("No supported beam candidate identified.")
    

    two_component_params = result_two.x if result_two is not None else None
    return (vgrid, bhat, f_obs, countmask, core_params, two_component_params, beam_init)


if __name__ == '__main__':
    tstart = datetime(2025, 3, 22, 0, 0, 0)
    tend = datetime(2025, 3, 22, 23, 59, 59)

    data = spandata(tstart, tend, loader='pyspedas', CLIP=True)

    L2_data = data.init_psp_vdf()
    L3_data = data.init_psp_moms()

    fig, slider = plotter.interactive_bimax(L2_data, L3_data, fit_at_time, tidx=21172)

    plotter.plt.show(block=True)