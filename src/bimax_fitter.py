import numpy as np

def one_component_bimax(bhat, vgrid, params):
    n, vx, vy, vz, wpara, wperp = params

    # normalizing the magnetic field unit vector, just incase it is not normalized when provided
    bhat = bhat / np.linalg.norm(bhat)

    # velocity grid
    VX, VY, VZ = vgrid[0], vgrid[1], vgrid[2] 

    # core distribution function
    vpara_sq = ((VX - vx) * bhat[0] + (VY - vy) * bhat[1] + (VZ - vz) * bhat[2])**2
    vperp_sq = np.maximum((VX - vx)**2 + (VY - vy)**2 + (VZ - vz)**2 - vpara_sq, 0.0)
    f = (n / (np.pi**1.5 * wpara * wperp**2)) * np.exp(-(vpara_sq / wpara**2 + vperp_sq / wperp**2)) 

    return f

def two_component_bimax(bhat, vgrid, params):
    ncore, vxcore, vycore, vzcore, wpara_core, wperp_core, nbeam_ncore_ratio, vdrift_beam, wpara_beam, wperp_beam = params

    # normalizing the magnetic field unit vector, just incase it is not normalized when provided
    bhat = bhat / np.linalg.norm(bhat)

    # velocity grid
    VX, VY, VZ = vgrid[0], vgrid[1], vgrid[2] 

    # core distribution function
    vpara_minus_vcore_para_sq = ((VX - vxcore) * bhat[0] + (VY - vycore) * bhat[1] + (VZ - vzcore) * bhat[2])**2
    vperp_minus_vcore_perp_sq = np.maximum((VX - vxcore)**2 + (VY - vycore)**2 + (VZ - vzcore)**2 - vpara_minus_vcore_para_sq, 0.0)
    f_core = (ncore / (np.pi**1.5 * wpara_core * wperp_core**2)) * np.exp(-(vpara_minus_vcore_para_sq / wpara_core**2 + vperp_minus_vcore_perp_sq / wperp_core**2)) 

    # beam distribution function
    nbeam = ncore * nbeam_ncore_ratio
    vxbeam, vybeam, vzbeam = np.array([vxcore, vycore, vzcore]) + vdrift_beam * bhat
    vpara_minus_vbeam_para_sq = ((VX - vxbeam) * bhat[0] + (VY - vybeam) * bhat[1] + (VZ - vzbeam) * bhat[2])**2
    vperp_minus_vbeam_perp_sq = np.maximum((VX - vxbeam)**2 + (VY - vybeam)**2 + (VZ - vzbeam)**2 - vpara_minus_vbeam_para_sq, 0.0)
    f_beam = (nbeam / (np.pi**1.5 * wpara_beam * wperp_beam**2)) * np.exp(-(vpara_minus_vbeam_para_sq / wpara_beam**2 + vperp_minus_vbeam_perp_sq / wperp_beam**2)) 

    # adding the two components together
    return f_core + f_beam


def three_component_bimax(bhat, vgrid, params):
    ncore, vxcore, vycore, vzcore, wpara_core, wperp_core,\
    nneck_ncore_ratio, vdrift_neck, wpara_neck, wperp_neck,\
    nbeam_ncore_ratio, vdrift_beam, wpara_beam, wperp_beam = params

    # normalizing the magnetic field unit vector, just incase it is not normalized when provided
    bhat = bhat / np.linalg.norm(bhat)

    # velocity grid
    VX, VY, VZ = vgrid[0], vgrid[1], vgrid[2] 

    # core distribution function
    vpara_minus_vcore_para_sq = ((VX - vxcore) * bhat[0] + (VY - vycore) * bhat[1] + (VZ - vzcore) * bhat[2])**2
    vperp_minus_vcore_perp_sq = np.maximum((VX - vxcore)**2 + (VY - vycore)**2 + (VZ - vzcore)**2 - vpara_minus_vcore_para_sq, 0.0)
    f_core = (ncore / (np.pi**1.5 * wpara_core * wperp_core**2)) * np.exp(-(vpara_minus_vcore_para_sq / wpara_core**2 + vperp_minus_vcore_perp_sq / wperp_core**2)) 

    # neck distribution function
    nneck = ncore * nneck_ncore_ratio
    vxneck, vyneck, vzneck = np.array([vxcore, vycore, vzcore]) + vdrift_neck * bhat
    vpara_minus_vneck_para_sq = ((VX - vxneck) * bhat[0] + (VY - vyneck) * bhat[1] + (VZ - vzneck) * bhat[2])**2
    vperp_minus_vneck_perp_sq = np.maximum((VX - vxneck)**2 + (VY - vyneck)**2 + (VZ - vzneck)**2 - vpara_minus_vneck_para_sq, 0.0)
    f_neck = (nneck / (np.pi**1.5 * wpara_neck * wperp_neck**2)) * np.exp(-(vpara_minus_vneck_para_sq / wpara_neck**2 + vperp_minus_vneck_perp_sq / wperp_neck**2)) 

    # beam distribution function
    nbeam = ncore * nbeam_ncore_ratio
    vxbeam, vybeam, vzbeam = np.array([vxcore, vycore, vzcore]) + vdrift_beam * bhat
    vpara_minus_vbeam_para_sq = ((VX - vxbeam) * bhat[0] + (VY - vybeam) * bhat[1] + (VZ - vzbeam) * bhat[2])**2
    vperp_minus_vbeam_perp_sq = np.maximum((VX - vxbeam)**2 + (VY - vybeam)**2 + (VZ - vzbeam)**2 - vpara_minus_vbeam_para_sq, 0.0)
    f_beam = (nbeam / (np.pi**1.5 * wpara_beam * wperp_beam**2)) * np.exp(-(vpara_minus_vbeam_para_sq / wpara_beam**2 + vperp_minus_vbeam_perp_sq / wperp_beam**2)) 


    # adding the two components together
    return f_core + f_neck + f_beam