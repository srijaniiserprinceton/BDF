import pyspedas, os, cdflib
from pathlib import Path
from datetime import datetime
import pyspedas.psp.config as cfg
import xarray as xr
import numpy as np

# loading credentials, if any, for proprietary data access
CREDENTIALS = None
package_dir = os.getcwd()
with open(f"{package_dir}/.credentials", "r") as f:
    CREDENTIALS = f.read().splitlines()

if CREDENTIALS:
    # renaming the PSP_DATA_DIR to the cluster data connected using sshfs
    os.environ["PSP_DATA_DIR"] = CREDENTIALS[2]

cfg.CONFIG["sweap_remote_data_dir"] = 'https://sweap.cfa.harvard.edu/pub/data/sci/'

class spandata:
    def __init__(self, tstart, tend, loader='pyspedas', CLIP=True):
        self.tstart = tstart
        self.tend = tend
        self.loader = loader
        self.CLIP = CLIP

        self.trange = [self.tstart.strftime("%Y-%m-%d/%H:%M:%S"), self.tend.strftime("%Y-%m-%d/%H:%M:%S")]

    def load_span_L2_files_pyspedas(self):
        if CREDENTIALS:
            files = pyspedas.psp.spi(self.trange, datatype='spi_sf00', level='L2', notplot=True, time_clip=True, downloadonly=True, last_version=True, get_support_data=True, username=CREDENTIALS[0], password=CREDENTIALS[1])
        else:
            files = pyspedas.psp.spi(self.trange, datatype='spi_sf00_8dx32ex8a', level='l2', notplot=True, time_clip=True, downloadonly=True, last_version=True, get_support_data=True)

        return files
    
    def load_span_L3_files_pyspedas(self):
        if CREDENTIALS:
            files = pyspedas.psp.spi(self.trange, datatype='spi_sf00', level='L3', notplot=True, time_clip=True, downloadonly=True, last_version=True, username=CREDENTIALS[0], password=CREDENTIALS[1])
        else:
            files = pyspedas.psp.spi(self.trange, datatype='spi_sf00_l3_mom', level='l3', notplot=True, time_clip=True, downloadonly=True, last_version=True)

        return files
    
    def load_span_L2_files_cluster(self):
        # range of dates
        yyyymmdd_arr = pd.date_range(start=self.tstart, end=self.tend, freq="1d")

        if cdflib is None:
            raise ImportError("cdflib is required to read CDF files.")

        files = []
        for yyyymmdd in yyyymmdd_arr:
            yyyy, mm = yyyymmdd[:4], yyyymmdd[4:6]
            psp_data_dir = os.getenv("PSP_DATA_DIR")

            if not psp_data_dir:
                raise EnvironmentError("Set PSP_DATA_DIR to the root of your PSP data tree.")

            path = Path(psp_data_dir) / "sweap/spi/L2/spi_sf00" / yyyy / mm / f"psp_swp_spi_sf00_L2_{yyyymmdd}_v00.cdf"

            files.append(path)

        return files

    # def load_mag_L3_data_pyspedas(self, tstart, tend):

    #     return bvec
    
    # def load_mag_L3_data_cluster(self, tstart, tend):

    #     return bvec

    def init_psp_vdf(self):
        # Constants
        mass_p = 0.010438870        # eV/(km^2/s^2)
        charge_p = 1

        if self.loader == 'pyspedas':
            files = self.load_span_L2_files_pyspedas()
        if self.loader == 'cluster':
            files = self.load_span_L2_files_cluster()

        if len(files) > 1:
            xr_data = xr.concat([cdflib.cdf_to_xarray(f).drop_vars(['ROTMAT_SC_INST']) for f in files], dim='Epoch')
        else:
            xr_data = cdflib.cdf_to_xarray(*files)

        xr_time_array = np.asarray(cdflib.cdfepoch.to_datetime(xr_data['Epoch'].data))
        xr_data['Epoch'] = xr_time_array

        # Clip the dataset if CLIP flag is set to be true.
        if self.CLIP is True:
            xr_data = xr_data.sel(Epoch=slice(self.trange[0], self.trange[-1]))
            xr_time_array = xr_data.Epoch.data

        # Differential energy flux taken from PSP
        energy_flux = xr_data.EFLUX.data

        energy = xr_data.ENERGY.data
        theta  = xr_data.THETA.data
        phi    = xr_data.PHI.data

        counts = xr_data.DATA.data

        theta_dim = 8
        phi_dim = 8
        energy_dim = 32

        LEN = energy_flux.shape[0]

        # Now reshape all of our data: phi_dim, energy_dim, phi_dim
        eflux_sort  = energy_flux.reshape(LEN, phi_dim, energy_dim, theta_dim)
        theta_sort  = theta.reshape(LEN, phi_dim, energy_dim, theta_dim)
        phi_sort    = phi.reshape(LEN, phi_dim, energy_dim, theta_dim)
        energy_sort = energy.reshape(LEN, phi_dim, energy_dim, theta_dim)

        count_sort  = counts.reshape(LEN, phi_dim, energy_dim, theta_dim)

        # Convert the data to be in uniform shape (E, theta, phi)
        eflux_sort  = np.transpose(eflux_sort, [0, 2, 3, 1])
        theta_sort  = np.transpose(theta_sort, [0, 2, 3, 1])
        phi_sort    = np.transpose(phi_sort, [0, 2, 3, 1])
        energy_sort = np.transpose(energy_sort, [0, 2, 3, 1])
        count_sort  = np.transpose(count_sort, [0, 2, 3, 1])

        # Resort the arrays so the energy is increasing
        eflux_sort  = eflux_sort[:, ::-1, :, :]  
        theta_sort  = theta_sort[:, ::-1, :, :]  
        phi_sort    = phi_sort[:, ::-1, :, :]    
        energy_sort = energy_sort[:, ::-1, :, :]
        count_sort  = count_sort[:, ::-1, :, :]

        # Convert energy flux into differential energy flux
        vdf = eflux_sort * ((mass_p * 1e-10)**2) /(2 * energy_sort**2)      # 1e-10 is used to convert km^2 to cm^2

        # number_flux = eflux_sort/energy_sort
        # vdf = number_flux * (mass_p**2)/((2E-5)*energy_sort)

        # Generate the xarray dataArrays for each value we are going to pass
        xr_eflux  = xr.DataArray(eflux_sort,  dims = ['time', 'energy_dim', 'theta_dim', 'phi_dim'], coords = dict(time = xr_time_array, energy_dim = np.arange(32), theta_dim = np.arange(8), phi_dim = np.arange(8)), attrs={'units':'eV/cm2-s-ster-eV', 'fillval' : 'np.array([nan], dtype=float32)', 'validmin':'0.001', 'validmax' : '1e+16', 'scale' : 'log'})
        xr_energy = xr.DataArray(energy_sort, dims = ['time', 'energy_dim', 'theta_dim', 'phi_dim'], coords = dict(time = xr_time_array, energy_dim = np.arange(32), theta_dim = np.arange(8), phi_dim = np.arange(8)), attrs={'units':'eV', 'fillval' : 'np.array([nan], dtype=float32)', 'validmin':'0.01', 'validmax' : '100000.', 'scale' : 'log'})
        xr_phi    = xr.DataArray(phi_sort,    dims = ['time', 'energy_dim', 'theta_dim', 'phi_dim'], coords = dict(time = xr_time_array, energy_dim = np.arange(32), theta_dim = np.arange(8), phi_dim = np.arange(8)), attrs={'units':'degrees', 'fillval' : 'np.array([nan], dtype=float32)', 'validmin':'-180', 'validmax' : '360', 'scale' : 'linear'})
        xr_theta  = xr.DataArray(theta_sort,  dims = ['time', 'energy_dim', 'theta_dim', 'phi_dim'], coords = dict(time = xr_time_array, energy_dim = np.arange(32), theta_dim = np.arange(8), phi_dim = np.arange(8)), attrs={'units':'degrees', 'fillval' : 'np.array([nan], dtype=float32)', 'validmin':'-180', 'validmax' : '360', 'scale' : 'linear'})
        xr_vdf    = xr.DataArray(vdf,         dims = ['time', 'energy_dim', 'theta_dim', 'phi_dim'], coords = dict(time = xr_time_array, energy_dim = np.arange(32), theta_dim = np.arange(8), phi_dim = np.arange(8)), attrs={'units':'s^3/cm^6', 'fillval' : 'np.array([nan], dtype=float32)', 'validmin':'0.001', 'validmax' : '1e+16', 'scale' : 'log'})
        xr_count  = xr.DataArray(count_sort,  dims = ['time', 'energy_dim', 'theta_dim', 'phi_dim'], coords = dict(time = xr_time_array, energy_dim = np.arange(32), theta_dim = np.arange(8), phi_dim = np.arange(8)), attrs={'units':'integer', 'fillval' : 'np.array([0], dtype=float32)', 'validmin':'0', 'validmax' : '2048', 'scale' : 'linear'})
        xr_unix   = xr.DataArray(xr_time_array, dims=['time'], coords=dict(time = xr_time_array), attrs={'units' : 'time', 'description':'Unix time'}) 

        # Generate the xarray.Dataset
        xr_ds = xr.Dataset({
                            'time' : xr_unix,
                            'eflux'  : xr_eflux,
                            'energy' : xr_energy,
                            'phi' : xr_phi,
                            'theta' : xr_theta,
                            'vdf' : xr_vdf,
                            'counts' : xr_count
                        },
                        attrs={'description' : 'SPAN-i data recast into proper format. VDF unit is in s^3/cm^6.'})
        
        return(xr_ds)
    
    def init_psp_moms(self):
        files = self.load_span_L3_files_pyspedas()
        # Check if there are multiple datasets loaded for the interval.
        if len(files) > 1:
            xr_data = xr.concat([cdflib.cdf_to_xarray(f, to_datetime=False).drop_vars(['ROTMAT_SC_INST']) for f in files], dim='Epoch')
        else:
            xr_data = cdflib.cdf_to_xarray(*files, to_datetime=False)

        xr_time_array = np.asarray(cdflib.cdfepoch.to_datetime(xr_data['Epoch'].data))
        xr_data['Epoch'] = xr_time_array

        if self.CLIP is True:
            xr_data = xr_data.sel(Epoch=slice(self.trange[0], self.trange[-1]))
        
        return(xr_data)
    

if __name__=='__main__':
    tstart, tend = datetime(2025,3,22,0,0,0), datetime(2025,3,22,23,0,0)
    loader = 'pyspedas'
    CLIP = True

    # making the data loader class
    data = spandata(tstart, tend, loader=loader, CLIP=CLIP)

    # L2 data
    L2_data = data.init_psp_vdf()

    # L3 data
    L3_data = data.init_psp_moms()