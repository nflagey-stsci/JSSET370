# This code fetches the SC Clock times in the time period a given observation
# was performed. It then models the drift of the SC Clock times, including any
# clock adjustment. The model is then used to correct the FITS times

# ===== IMPORTS =============================================================

import sys

from astropy.io import fits
from astropy.modeling import models, fitting, Fittable1DModel, Parameter
from datetime import datetime, timedelta
from get_engdb import get_telem
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize_scalar
from scipy.signal import step
import sqlite3


# ===== CONSTANTS =============================================================

# Number of data points required from the SC Clock
n_clock = 200

# Datetime format
dt_format = "%Y-%m-%dT%H:%M:%S.%f"
# Datetime plot format
locator = mdates.AutoDateLocator()
formatter = mdates.ConciseDateFormatter(locator)

# File with all clock adjustments (TODO: need to update this automatically)
scc_adj_fn = Path('clock_adjustments_2022001_2026338.csv')

# Fitter
# fitter = fitting.LinearLSQFitter()
fitter = fitting.LevMarLSQFitter()


# ===== MAIN FUNCTIONS ========================================================

def correct_times(fits_fn, scc_adj_df):

    # Open FITS
    with (fits.open(fits_fn) as fits_hdul):

        # ----- Collect header parameters -----

        # Getting parameters from primary header
        ngroups = fits_hdul[0].header['NGROUPS']
        nframes = fits_hdul[0].header['NFRAMES']
        nints = fits_hdul[0].header['NINTS']
        groupgap = fits_hdul[0].header['GROUPGAP']
        nresets = fits_hdul[0].header['NRESETS']
        tframe = fits_hdul[0].header['TFRAME']
        drpfrms3 = fits_hdul[0].header['DRPFRMS3']
        instrume = fits_hdul[0].header['INSTRUME']
        subarray = fits_hdul[0].header['SUBARRAY']
        readpatt = fits_hdul[0].header['READPATT']
        zerofram = fits_hdul[0].header['ZEROFRAM']
        sctarate = fits_hdul[0].header['SCTARATE']
        date_beg = fits_hdul[0].header['DATE-BEG']
        date_end = fits_hdul[0].header['DATE-END']

        # Abort if segmented file
        try:
            # if the INTSTART and INTEND keywords are not present, check that
            # this is a combined file where all NINTS are present
            int_start = fits_hdul[0].header['INTSTART']
            int_end = fits_hdul[0].header['INTEND']
            if int_end - int_start + 1 != nints:
                print('Please combine segmented files into a continuous FITS.')
                sys.exit()
        except KeyError:
            # if the INTSTART and INTEND keywords are not present, assume this
            # is not a segmented file
            pass

        # ----- Get numResetRows for that visit file -----

        # Get numResetRows from db file
        nresetrows = get_num_reset_rows(
            instrume=instrume, subarray=subarray, readpatt=readpatt
        )

        # ----- Collect GROUP and INT_TIMES tables -----

        # Getting all info from GROUP and INT_TIMES tables
        groups_rec = fits_hdul['GROUP'].data
        inttimes_rec = fits_hdul['INT_TIMES'].data
        # Convert to pd.DF to make it easier to play with
        groups_df = pd.DataFrame(groups_rec)
        inttimes_df = pd.DataFrame(inttimes_rec)
        # Drop bary_end_time and helio_end_time because of data type issue
        groups_df.drop(columns=['bary_end_time', 'helio_end_time'],
                       inplace=True)

        # ----- Look for SC Clock Adjustments -----

        # Find out if there was a SC Clock adjustment during the visit
        sel_scc_adj_df = scc_adj_df[
            (scc_adj_df['end_time'] >= date_beg)
            & (scc_adj_df['start_time'] <= date_end)
        ].copy()
        # Find last Adjustment before and first Adjustment after
        scc_adj_bef = pd.to_datetime(
            scc_adj_df[scc_adj_df['end_time'] < date_beg]['end_time']
            .values[-1]
        )
        scc_adj_aft = pd.to_datetime(
            scc_adj_df[scc_adj_df['start_time'] > date_end]['start_time']
            .values[0]
        )
        sel_scc_adj_df['start_mjd'] = (pd.to_datetime(
            sel_scc_adj_df['start_time']) - pd.Timestamp('1970-01-01')
        ) / pd.Timedelta('1D')
        sel_scc_adj_df['end_mjd'] = (pd.to_datetime(
            sel_scc_adj_df['end_time']) - pd.Timestamp('1970-01-01')
        ) / pd.Timedelta('1D')

        # ----- Fetch SC Clock times -----

        # Fetch SC clock times from last adjustment before the visit to first
        # adjustment after the visit
        scc_df = fetch_scclock(scc_adj_bef, scc_adj_aft)
        # Compute MJD
        scc_df['mjd'] = (
            pd.to_datetime(scc_df['time']) - pd.Timestamp('1970-01-01')
        ) / pd.Timedelta('1D')
        scc_df['diff_seconds'] = scc_df['value'] / 1e6
        # define expected results for optimizer
        scc_x = pd.to_datetime(scc_df['time'])
        scc_y = scc_df['diff_seconds'].values

        # ----- Model SC Clock times -----
        model_scclock(scc_df, sel_scc_adj_df, date_beg, date_end)


        # goal should be to get a SC Clock never larger than +\- 32ms
        # breakpoint()


def get_num_reset_rows(instrume: str, subarray: str, readpatt: str) -> float:
    """Return NumResetRows and FrameReadTime from SubarrayFrameTime table for given instrument
    and subarray."""

    num_reset_rows = 0
    where_oss = f"AND OSS_Version <= '012.000.000.000' ORDER BY OSS_Version DESC LIMIT 1"

    query = (f"SELECT NumResetRows "
             f"FROM SubarrayFrameTime "
             f"WHERE UPPER(Instrument) = '{instrume}' "
             f"AND SubarrayName = '{subarray}' ")

    query1 = query + where_oss

    # Connect to the prd.db file and extract the necessary information
    # +++ TFD NOTE THIS MIGHT STILL CHANGE BASED ON FEEDBACK FROM SEs
    try:
        prd_db = sqlite3.connect('prd.db')
        db_cursor = prd_db.cursor()
        # print("Executing: ", query1)
        db_cursor.execute(query1)
        db_row = db_cursor.fetchone()
        num_reset_rows = db_row[0]
        if num_reset_rows is None:
            # Try query with ReadoutPattern
            # print("NumResetRows not found, try with ReadoutPattern.")
            where_readpatt = f"AND ReadoutPattern = '{readpatt}' "
            query2 = query + where_readpatt + where_oss
            # print("Executing: ", query2)
            db_cursor.execute(query2)
            db_row = db_cursor.fetchone()
            num_reset_rows = db_row[0]
            if num_reset_rows is None:
                # print("NumResetRows not found, using value of 0.")
                num_reset_rows = 0
    except sqlite3.Error as err:
        print(f"NumResetRows query FAILED: {err}")
        raise
    finally:
        if prd_db:
            prd_db.close()

    return num_reset_rows


def fetch_scclock(date_beg, date_end):
    # define mnemonic and start/end
    mnemonics = [("FGDP_SCTA_OFFSET_D", True)]
    visits = [{"start_time": date_beg, "end_time": date_end}]
    # execute query, increasing time window if needed
    sc_clock_df = get_telem(mnemonics, visits)
    if sc_clock_df.empty:
        print('No telemetry data found: increasing time window ...')
        new_date_beg = date_beg
        new_date_end = date_end
        # get some data before the observation
        while True:
            new_date_beg = (
                    pd.to_datetime(new_date_beg) - timedelta(hours=12)) \
                .strftime(dt_format)
            visits = [{"start_time": new_date_beg,
                       "end_time": date_end}]
            sc_clock_df = get_telem(mnemonics, visits)
            # Stop when we have collected enough data points
            if len(sc_clock_df) >= n_clock / 2:
                break
        # get some data after the observation
        while True:
            new_date_end = (
                    pd.to_datetime(new_date_end) + timedelta(hours=12)) \
                .strftime(dt_format)
            visits = [{"start_time": date_beg,
                       "end_time": new_date_end}]
            sc_clock_df = get_telem(mnemonics, visits)
            if len(sc_clock_df) >= n_clock:
                break
        # now fetch TLM in the new time window
        visits = [{"start_time": new_date_beg,
                   "end_time": new_date_end}]
        sc_clock_df = get_telem(mnemonics, visits)

    return sc_clock_df


def model_scclock(scc_df, sel_scc_adj_df, date_beg, date_end):
    # from beginning to end, model in pieces, broken at each adjustment
    n_pieces = 1 + 2 * len(sel_scc_adj_df)
    n_adj = len(sel_scc_adj_df)
    # breaks
    breaks = np.sort(np.concat([sel_scc_adj_df['start_mjd'].values,
                                sel_scc_adj_df['end_mjd'].values]))
    # fit with a piecewise linear model
    PiecewiseLinear = make_piecewise_linear_model(
        breaks=breaks
    )
    model = PiecewiseLinear()
    piecefunc = fitter(model, scc_df['mjd'], scc_df['diff_seconds'])

    # ----- Plot for debug -----

    # quick plot
    fig, ax = plt.subplots()
    # data
    ax.plot(scc_df['time'], scc_df['diff_seconds'],
            '+', alpha=0.75, label='SC Clock Data')
    # fit
    ax.plot(scc_df['time'], piecefunc(scc_df['mjd']), label='Fit')
    ylim = ax.get_ylim()
    # data - fit
    ax.plot(scc_df['time'], scc_df['diff_seconds'] - piecefunc(scc_df['mjd']) - .1,
            'c+', alpha=.75, label='SC Clock Data (corrected)')
    # observation range
    r = Rectangle((mdates.date2num(pd.to_datetime(date_beg)), ylim[0]),
                  width=mdates.date2num(pd.to_datetime(date_end))
                        - mdates.date2num(pd.to_datetime(date_beg)),
                  height=(ylim[1] - ylim[0]),
                  alpha=0.2, color='red', label='Science Visit Range')
    ax.add_artist(r)
    # +/- 32ms
    xlim = ax.get_xlim()
    ax.hlines([-.132, -.068], xlim[0], xlim[1],
              color='black', linestyle='dashed', alpha=0.25)
    ax.legend()
    ax.set_ylabel('SC Clock Discrepancy (s)')
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)


    plt.show()


def make_piecewise_linear_model(breaks):
    """
    Create a continuous piecewise-linear Astropy model with fixed breakpoints.
    Parameters
    ----------
    breaks : array-like
        Sorted breakpoint locations.

    Returns
    -------
    PiecewiseLinear : Fittable1DModel subclass

    Examples
    -------
    >>> PiecewiseLinear = make_piecewise_linear_model(breaks=[10, 20, 30])
    >>> model = PiecewiseLinear(
    >>>             int0=5,
    >>>             sl0=1,
    >>>             sl1=2,
    >>>             sl2=-1,
    >>>             sl3=0.5
    >>> )
    """

    # Number of pieces from number of breaks
    breaks = np.asarray(breaks, dtype=float)
    n_pieces = len(breaks) + 1

    # Collect arguments
    attrs = {
        "int0": Parameter(default=0.0),
        "_breaks": breaks,
    }
    for i in range(n_pieces):
        attrs[f"sl{i}"] = Parameter(default=1. if i % 2 == 0 else -1.)

    # Evaluate function
    @staticmethod
    def evaluate(x, *params):
        # Ensure X is a numpy array
        x = np.asarray(x, dtype=float)
        # Get all the slopes and first intercept
        intercept0 = params[0]
        slopes = np.asarray(params[1:], dtype=float).ravel()
        n_seg = len(slopes)
        # Compute intercepts recursively to guarantee continuity
        intercepts = np.empty(n_seg)
        intercepts[0] = intercept0[0] if type(intercept0) == np.ndarray\
            else intercept0
        for i in range(1, n_seg):
            intercepts[i] = (
                intercepts[i - 1]
                + (slopes[i - 1] - slopes[i])
                * breaks[i - 1]
            )
        # Define boundaries
        bounds = np.concatenate(
            ([-np.inf], breaks, [np.inf])
        )
        # Initiate output
        y = np.empty_like(x, dtype=float)
        # Loop over each piece
        for i in range(n_pieces):
            # where is the piece defined?
            mask = (
                (x >= bounds[i]) &
                (x < bounds[i + 1])
            )
            # what values does it take?
            y[mask] = (
                slopes[i] * x[mask] +
                intercepts[i]
            )
        # Last point
        y[x == bounds[-1]] = (
            slopes[-1] * x[x == bounds[-1]]
            + intercepts[-1]
        )

        return y

    attrs["evaluate"] = evaluate

    return type(
        "PiecewiseLinear",
        (Fittable1DModel,),
        attrs
    )


# ===== EXECUTION =============================================================

# Parse SC Clock Adjustments
scc_adj_df = pd.read_csv(scc_adj_fn)
scc_adj_df['start_time'] = pd.to_datetime(
    scc_adj_df['start_time'], format='mixed'
)
scc_adj_df['end_time'] = pd.to_datetime(
    scc_adj_df['end_time'], format='mixed'
)

# Find all FITS files
fits_fns = sorted(Path('fitsfiles').glob('*fits'))

print('Files with new group end times more than 64ms away from the old')
print('fits_fn, readpatt, subarray, f_discrepancies, mean_discrepancy(ms), max_discrepancy(ms)'
      ' ---> after average offset correction')
for fits_fn in fits_fns:
    # if 'jw05177001001_04102_00001' in fits_fn.name:
    # if ('jw02454' in fits_fn.name) & ('ALLSEG' in fits_fn.name):
    # if ('jw01729' in fits_fn.name) & ('seg' not in fits_fn.name):
    # if ('jw03838001001_' in fits_fn.name) & ('seg' not in fits_fn.name):
    if ('jw04008' in fits_fn.name) & ('nrs' in fits_fn.name) & ('seg' not in fits_fn.name):
    # if ('jw02334' in fits_fn.name) & ('nrs' in fits_fn.name) & ('seg' not in fits_fn.name):
    # if ('2457' in fits_fn.name) & ('nrs' in fits_fn.name):
    # if ('jw01373' in fits_fn.name) & ('nrc' in fits_fn.name):
        correct_times(fits_fn, scc_adj_df)
