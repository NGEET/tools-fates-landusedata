import xarray as xr
import sys
import numpy as np
from collections import Counter

COMMON_CAP_THRESHOLD = 1.0e-15

NO_DATA_FLAGS = ("_FillValue", "missing_value")


def nodata_flags(da):
    """Collect no-data flags from attrs/encoding, plus any user-supplied value(s)."""
    flags = []
    for source in (da.attrs, da.encoding):
        for key in NO_DATA_FLAGS:
            val = source.get(key)
            if val is not None:
                flags.extend(np.atleast_1d(val).tolist())

    print(f"flags: {flags}")
        
    return list(set(flags))


def CheckSrcLandData(ds,mask_name):

    spatial_dims = ("lat","lon")
    lat_name, lon_name = spatial_dims
    
    if mask_name not in ds:
        raise KeyError(f"'{mask_name}' not found in dataset. "
                       f"Available variables: {list(ds.data_vars)}")

    land = ds[mask_name] > 0     # NaN > 0 evaluates to False, so NaN is "not land"
    n_land = int(land.sum())
    if n_land == 0:
        print(f"Warning: no cells with {mask_name} > 0; nothing to check.")
        return {}

    problems = {}
    for name, da in ds.data_vars.items():

        # Skip LANDFRAC itself, non-gridded variables, and non-numeric variables
        if name == mask_name:
            continue
        if not set(spatial_dims).issubset(da.dims):
            print(f"ignoring data check on {name}, as it has no geog coordinates")
            continue
        if not np.issubdtype(da.dtype, np.number):
            continue

        # Flag NaNs (decoded fill values) and any explicit no-data values.
        # Cast flags to the array's dtype: float32(1e36) != float64(1e36)!
        bad = da.isnull()
        for flag in nodata_flags(da):
            # apply to or operator, superset on isnull and all flags
            bad = bad | (da == np.asarray(flag, dtype=da.dtype))

        # xarray broadcasts by dimension name, so a (lat, lon) mask
        # applies across every slice of a (time, lat, lon) variable.
        bad_on_land = bad & land
        n_bad = int(bad_on_land.sum())
        if n_bad == 0:
            continue

        # Collapse extra dims to find which (lat, lon) cells have any bad values
        extra_dims = [d for d in da.dims if d not in spatial_dims]
        bad_cells = bad_on_land.any(dim=extra_dims) if extra_dims else bad_on_land
        bad_cells = bad_cells.transpose(lat_name, lon_name)

        idx = np.argwhere(bad_cells.values)
        examples = [(float(ds[lat_name].values[i]), float(ds[lon_name].values[j]))
                    for i, j in idx[:max_examples]]

        problems[name] = {
            "n_bad_values": n_bad,
            "n_bad_cells": len(idx),
            "examples_lat_lon": examples,
        }

        if problems:
            lines = [f"Found no-data values where {mask_name} > 0 "
                     f"({n_land} land cells checked):"]
            for name, info in problems.items():
                lines.append(f"  {name}: {info['n_bad_values']} bad values in "
                             f"{info['n_bad_cells']} land cells; "
                             f"e.g. (lat, lon) = {info['examples_lat_lon']}")
            message = "\n".join(lines)
            print(message)
            sys.exit(1)
        else:
            print(f"OK: all gridded variables valid on {n_land} land cells.")

    return problems
        

def ImportRegridTarget(filename):
    dataset = xr.open_dataset(filename)

    # Check the file type
    dim_list = list(dataset.dims)
    if all(item not in dim_list for item in ['lsmlat','gridcell']):
        raise TypeError("incorrect file, must be surface dataset")

    # Prepare the the regrid dataset
    dataset = _RegridTargetPrep(dataset)

    return dataset


def _RegridTargetPrep(regrid_target):
    """
    Rename the CLM surface data file regrid target lat/lon dimensions

    The CLM surface datasets use a dimensions name that is not recognizable
    by esmf.  As such, this function renames the dimensions.  It also adds
    lat/lon coordinates based on the LONGXY and LATIXY variables.
    """

    # Skip if lat and lon are already the dimension names
    if "lat" in regrid_target.dims and "lon" in regrid_target.dims:
        return regrid_target

    # Drop dimension variables if they already exist
    regrid_target = regrid_target.drop_vars("lat", errors="ignore")
    regrid_target = regrid_target.drop_vars("lon", errors="ignore")

    # Rename dimensions and add coordinates
    if 'lsmlat' in regrid_target.dims:
        regrid_target = regrid_target.rename({'lsmlat':'lat','lsmlon':'lon'})
        regrid_target['lon'] = regrid_target.LONGXY.isel(lat=0)
        regrid_target['lat'] = regrid_target.LATIXY.isel(lon=0)
    elif 'gridcell' in regrid_target.dims:
        regrid_target['lon'] = regrid_target.LONGXY
        regrid_target['lat'] = regrid_target.LATIXY

    return regrid_target


# Open the LUH2 static data file
def ImportLUH2StaticFile(filename):
    dataset = xr.open_dataset(filename)
    if "lat_bnds" in dataset.var():
        dataset = dataset.rename({"lat_bnds": "lat_bounds", "lon_bnds": "lon_bounds"})
    # Check to see if the imported dataset has correct variables

    listcheck = ['ptbio', 'fstnf', 'carea', 'icwtr', 'ccode', 'lat_bounds', 'lon_bounds']
    if Counter(list(dataset.var())) != Counter(listcheck):
        raise TypeError("incorrect file, must be LUH2 static file")

    # dataset = dataset.drop(labels=['lat_bnds','lon_bnds'])

    # Convert all data from single to double precision
    dataset = dataset.astype("float64")
    return dataset


# Define the land/ocean mask based on the ice/water data
# from the LUH2 static data set
def DefineStaticMask(dataset):
    try:
        mask = xr.where(dataset.icwtr != 1, 1, 0)
    except AttributeError:
        raise AttributeError("incorrect dataset, must be static luh2 dataset")
    else:
        return mask


# TODO: add the follow common functions
# - write to files
# - read dataset into list of datasets
