import numpy as np
from datetime import datetime
from scipy.interpolate import griddata
import matplotlib.pyplot as plt; plt.ion() 
from matplotlib.widgets import Slider

from load_span_data import spandata
import bimax_fitter

# global variables
mass_p = 0.010438870      #proton mass in units eV/c^2 where c = 299792 km/s
charge_p = 1              #proton charge in units eV

def slice_plotter(L2_data, L3_data, tidx):   
    # creating the first snapshot of the interactive figure
    fig, ax = plt.subplots(1, 2, figsize=(15,10))
    cmap = 'inferno'

    # DATA FORMAT OF THE VDF: phi is along dimension 2, while theta is along 1, energy is along 0
    # choosing a cut through theta for plotting 
    theta_cut = 1

    phi_plane = L2_data['phi'].data[tidx,:,theta_cut,:]
    theta_plane = L2_data['theta'].data[tidx,:,theta_cut,:]
    energy_plane = L2_data['energy'].data[tidx,:,theta_cut,:]
    vel_plane = np.sqrt(2 * charge_p * energy_plane / mass_p)

    # VDF as a function of energy and phi. theta dimension is summed over
    df_phi = np.nansum(L2_data['vdf'].data[tidx], axis=1)

    vx_plane_phi = vel_plane * np.cos(np.radians(phi_plane)) * np.cos(np.radians(theta_plane))
    vy_plane_phi = vel_plane * np.sin(np.radians(phi_plane)) * np.cos(np.radians(theta_plane))
    vz_plane_phi = vel_plane *                                 np.sin(np.radians(theta_plane))

    vmin, vmax = -1, 8
    im1 = ax[1].contourf(np.transpose(vx_plane_phi), np.transpose(vy_plane_phi), np.log10(np.transpose(df_phi)),
                           cmap=cmap, rasterized='True')#, vmin=vmin, vmax=vmax)

    ax[1].set_xlim(-1000,0)
    ax[1].set_ylim(-500,500)
    ax[1].set_xlabel('$v_x$ km/s')
    ax[1].set_ylabel('$v_y$ km/s')
    ax[1].set_title('VDF SPAN-I $\\phi$-plane')
    ax[1].set_aspect('equal')

    # choosing a cut through phi for plotting
    phi_cut=1 

    phi_plane = L2_data['phi'].data[tidx,:,:,phi_cut]
    theta_plane = L2_data['theta'].data[tidx,:,:,phi_cut]
    energy_plane = L2_data['energy'].data[tidx,:,:,phi_cut]
    vel_plane = np.sqrt(2 * charge_p * energy_plane / mass_p)

    # VDF as a function of energy and theta (phi axis is summed over)
    df_theta = np.nansum(L2_data['vdf'].data[tidx], axis=2)

    vx_plane_theta = vel_plane * np.cos(np.radians(phi_plane)) * np.cos(np.radians(theta_plane))
    vy_plane_theta = vel_plane * np.sin(np.radians(phi_plane)) * np.cos(np.radians(theta_plane))
    vz_plane_theta = vel_plane *                                 np.sin(np.radians(theta_plane))

    # getting the solar wind velocity in the instrument frame
    vel_sc = np.linalg.norm(L3_data['VEL_INST'].data[tidx])

    # calculating the alfven velocity
    Bmag = np.linalg.norm(L3_data['MAGF_INST'].data[tidx])
    dens = L3_data['DENS'][tidx]
    valfven = 21.8 * Bmag / np.sqrt(dens)
    
    vel_hamlet = vel_sc + 1.0 * valfven

    im0 = ax[0].contourf(vx_plane_theta, vz_plane_theta, np.log10(df_theta),
                        cmap=cmap, rasterized='True')#, vmin=vmin, vmax=vmax)

    ax[0].set_xlim(-1200,0)
    ax[0].set_ylim(-600,600)
    ax[0].set_xlabel('$v_x$ km/s')
    ax[0].set_ylabel('$v_z$ km/s')
    time_str = str(L2_data['time'].data[tidx])
    ax[0].set_title(f'{time_str}')
    ax[0].set_aspect('equal')

def get_field_aligned_grid(vgrid, bhat, vcore):
    bhat = np.asarray(bhat, dtype=float)
    bhat = bhat / np.linalg.norm(bhat)

    # Transform into the core rest frame
    ux = vgrid[0] - vcore[0]
    uy = vgrid[1] - vcore[1]
    uz = vgrid[2] - vcore[2]

    # Parallel velocity
    vpara = ux*bhat[0] + uy*bhat[1] + uz*bhat[2]

    # Perpendicular velocity
    vperp = np.sqrt(np.maximum(ux**2 + uy**2 + uz**2 - vpara**2, 0.0))

    return vpara, vperp

def plot_bimax_comparison(vgrid, bhat, f_obs, countmask, fit_params, bimax_function, ngrid=150, decades=4,
                          cmap='plasma', ax=None, cax=None, fit_params_two=None):
    
    bhat = np.asarray(bhat, dtype=float)
    bhat = bhat / np.linalg.norm(bhat)

    vcore = np.asarray(fit_params[1:4])

    # --------------------------------------------------
    # 1. Transform observed velocity grid
    # --------------------------------------------------

    vpara, vperp = get_field_aligned_grid(vgrid, bhat, vcore)

    mask = (np.isfinite(f_obs) & np.isfinite(vpara) & np.isfinite(vperp) & (f_obs > 0) & countmask)

    # --------------------------------------------------
    # 2. Construct regular field-aligned grid
    # --------------------------------------------------

    vpara_axis = np.linspace(np.min(vpara[mask]) * 1.5, np.max(vpara[mask]) * 2, ngrid)
    vperp_axis = np.linspace(-np.max(vperp[mask]) * 1.5, np.max(vperp[mask]) * 1.5, 2*ngrid)

    VPERP, VPARA = np.meshgrid(vperp_axis, vpara_axis)

    # --------------------------------------------------
    # 3. Evaluate fitted VDF on regular grid
    # --------------------------------------------------

    # Construct an arbitrary perpendicular unit vector
    ref = np.eye(3)[np.argmin(np.abs(bhat))]

    eperp = np.cross(bhat, ref)
    eperp /= np.linalg.norm(eperp)

    # Transform regular grid back to instrument frame
    vx = (vcore[0] + VPARA*bhat[0] + VPERP*eperp[0])
    vy = (vcore[1] + VPARA*bhat[1] + VPERP*eperp[1])
    vz = (vcore[2] + VPARA*bhat[2] + VPERP*eperp[2])

    f_fit_grid = bimax_function(bhat, [vx, vy, vz], fit_params)

    # --------------------------------------------------
    # 4. Shared contour levels
    # --------------------------------------------------
    vmax = np.log10(np.max(f_obs[mask]))
    vmin = vmax - decades

    levels = np.linspace(vmin, vmax, 21)

    f_fit_grid = np.log10(np.maximum(f_fit_grid, 10**(vmin - 5)))

    # --------------------------------------------------
    # 5. Plotting
    # --------------------------------------------------
    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True, layout='constrained')
    else:
        fig = ax[0].figure

    # cf1 = ax[0].contourf(
    #     VPERP, VPARA, f_obs_grid,
    #     levels=levels,
    #     cmap=cmap, extend='both'
    # )

    vperp_all = np.concatenate([-vperp[mask], vperp[mask]])
    vpara_all = np.concatenate([vpara[mask], vpara[mask]])
    f_obs_all = np.concatenate([f_obs[mask], f_obs[mask]])

    cf1 = ax[0].tricontourf(vperp_all, vpara_all, np.log10(f_obs_all), levels=levels, cmap=cmap, extend='both')
    cf2 = ax[1].contourf(VPERP, VPARA, f_fit_grid, levels=levels, cmap=cmap, extend='both')

    if len(ax) == 3:
        ax[1].set_title('Core only')

        if fit_params_two is not None:
            f_two_grid = bimax_fitter.two_component_bimax(bhat, [vx, vy, vz], fit_params_two)

            ax[2].contourf(VPERP, VPARA, np.log10(np.maximum(f_two_grid, 10**(vmin - 5))),
                           levels=levels, cmap=cmap, extend='both')
            ax[2].set_title('Core + beam')

        else:
            ax[2].set_title('Core + beam')
            ax[2].text(0.5, 0.5, 'No supported beam fit', transform=ax[2].transAxes, ha='center', va='center')

    ax[0].set_title('Observed VDF')
    ax[1].set_xlim([vperp_axis.min(), vperp_axis.max()])
    ax[1].set_ylim([vpara_axis.min(), vpara_axis.max()])

    for a in ax:
        a.set_xlim(vperp_axis.min(), vperp_axis.max())
        a.set_ylim(vpara_axis.min(), vpara_axis.max())
        a.set_xlabel(r'$v_\perp$ (km/s)')
        a.axhline(0, color='gray', ls='--', lw=0.8)
        a.set_aspect('equal')

    ax[0].set_ylabel(r'$v_\parallel$ (km/s)')

    if cax is None:
        fig.colorbar(cf1, ax=ax, label=r'$\log_{10} f$')
    else:
        fig.colorbar(cf1, cax=cax, label=r'$\log_{10} f$')

    return fig, ax


def plot_fit_params(ax, core_params, two_params):

    ax.axis('off')
    ax.set_title('Fit parameters')

    names = [
        'n_c (cm^-3)',
        'Vx (km/s)',
        'Vy (km/s)',
        'Vz (km/s)',
        'Wpara (km/s)',
        'Wperp (km/s)'
    ]

    lines = [
        f"{'Core':15s} {'Single':>8s} {'Joint':>8s}",
        "-" * 34
    ]

    for i, name in enumerate(names):

        joint = (
            f"{two_params[i]:8.2f}"
            if two_params is not None else f"{'--':>8s}"
        )

        lines.append(
            f"{name:15s} {core_params[i]:8.2f} {joint}"
        )

    lines.extend(['', 'Beam', '-' * 34])

    if two_params is not None:

        ratio, drift, wpara, wperp = two_params[6:]

        lines.extend([
            f"n_b/n_c         {ratio:8.3f}",
            f"n_b (cm^-3)     {ratio * two_params[0]:8.2f}",
            f"Drift (km/s)    {drift:8.2f}",
            f"Wpara (km/s)    {wpara:8.2f}",
            f"Wperp (km/s)    {wperp:8.2f}"
        ])

    else:
        lines.append('No supported beam fit')

    ax.text(
        0.02, 0.95, '\n'.join(lines),
        transform=ax.transAxes,
        fontsize=10,
        family='monospace',
        va='top'
    )


def interactive_bimax(L2_data, L3_data, fit_function, tidx=0):

    fig, ax = plt.subplots(
        1, 4, figsize=(18, 8),
        gridspec_kw={'width_ratios': [1, 1, 1, 1.3]}
    )

    fig.subplots_adjust(
        left=0.06, right=0.91,
        bottom=0.16, top=0.9,
        wspace=0.2
    )

    # Fixed colorbar axis
    cax = fig.add_axes([0.935, 0.2, 0.015, 0.65])

    # Slider axis
    slider_ax = fig.add_axes([0.15, 0.06, 0.70, 0.035])

    ntime = min(
        len(L2_data['time']),
        len(L3_data['DENS'])
    )

    slider = Slider(
        slider_ax, 'Time index',
        0, ntime - 1,
        valinit=tidx, valstep=1,
        valfmt='%d'
    )

    last_idx = None

    def update(event=None):

        nonlocal last_idx

        idx = int(slider.val)

        if idx == last_idx:
            return

        fig.suptitle(f'Fitting time index {idx}...')
        fig.canvas.draw_idle()

        (
            vgrid, bhat, f_obs, countmask,
            core_params, two_params, beam_init
        ) = fit_function(L2_data, L3_data, idx)

        for a in ax:
            a.clear()

        cax.clear()
        cax.set_axes_locator(None)

        plot_bimax_comparison(
            vgrid, bhat, f_obs, countmask,
            core_params,
            bimax_fitter.one_component_bimax,
            ax=ax[:3],
            cax=cax,
            fit_params_two=two_params
        )

        plot_fit_params(
            ax[3], core_params, two_params
        )

        time_str = str(L2_data['time'].data[idx])

        fig.suptitle(
            f'Time index: {idx} | {time_str}'
        )

        last_idx = idx
        fig.canvas.draw_idle()

    # Update only after releasing the slider
    fig.canvas.mpl_connect(
        'button_release_event', update
    )

    # Plot the initial timestamp
    update()

    return fig, slider


def plot_to_check_beaminit(beam_init):
    xi = beam_init['centers']
    profile = beam_init['profile']
    idx = beam_init['beam_idx']

    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

    ax[0].plot(xi, np.log10(profile / np.nanmax(profile)), 'k.')

    ax[0].plot(xi, beam_init['smooth'], 'b-')
    ax[0].axvline(0, color='gray', ls='--')
    ax[0].axvline(xi[idx], color='r', ls='--')
    ax[0].set_ylabel('Log normalized VDF')

    ax[1].plot(xi, beam_init['curvature'])
    ax[1].axhline(0, color='gray', ls='--')
    ax[1].axvline(xi[idx], color='r', ls='--')
    ax[1].set_ylabel('Curvature')
    ax[1].set_xlabel(r'$u_\parallel/w_{\parallel,c}$')

    plt.tight_layout()


if __name__=='__main__':
    tstart, tend = datetime(2025,3,26,0,0,0), datetime(2025,3,26,23,0,0)
    loader = 'pyspedas'
    CLIP = True

    # making the data loader class
    data = spandata(tstart, tend, loader=loader, CLIP=CLIP)
    # L2 data
    L2_data = data.init_psp_vdf()
    # L3 data
    L3_data = data.init_psp_moms()

    # plotting the slice
    slice_plotter(L2_data, L3_data, 1000)
