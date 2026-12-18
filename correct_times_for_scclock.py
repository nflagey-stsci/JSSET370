# This code fetches the SC Clock times in the time period a given observation
# was performed. It then models the drift of the SC Clock times, including any
# clock adjustment. The model is then used to correct the FITS times

# ===== IMPORTS =============================================================

import sys

from astropy.io import fits
from astropy.modeling import models, fitting, Fittable1DModel, Parameter
from datetime import datetime, timedelta

from astropy.modeling.functional_models import Const1D

from get_engdb import get_telem
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import minimize_scalar
from scipy.signal import step
import sqlite3


# ===== CONSTANTS =============================================================

# Number of data points required from the SC Clock
n_clock = 200

# Drift in ms per day (about 0.5us per s)
drift_ms_per_day = 0.5e-3 * 3600 * 24

# Datetime format
dt_format = "%Y-%m-%dT%H:%M:%S.%f"
# Datetime plot format
locator = mdates.AutoDateLocator()
formatter = mdates.ConciseDateFormatter(locator)

# File with all clock adjustments (TODO: need to update this automatically)
scc_adj_fn = Path('clock_adjustments_2022001_2026338.csv')

# Fitter
lin_fitter = fitting.LinearLSQFitter()
nonlin_fitter = fitting.LevMarLSQFitter()

# Degree of the polynomial function for the drift
n_poly = 5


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
        # Add an MJD
        groups_df['mjd'] = (
            pd.to_datetime(groups_df['group_end_time'])
            - pd.Timestamp('1970-01-01')
        ) / pd.Timedelta('1D')

        # The group_number and integration_number from the records table is
        # giving the first group/int included in the next "image". We want the
        # last group/int instead so we shift all entries by 1 group down,
        # remove the first entry, and add a last entry ngroups/nints at the end

        # Get "image" group and integration ending numbers
        group_numbers = groups_df['group_number'].to_numpy()
        integration_numbers = groups_df['integration_number'].to_numpy()
        group_numbers = group_numbers - 1
        if zerofram:
            integration_numbers = np.where(
                group_numbers == -1,
                integration_numbers - 1,
                integration_numbers
            )
            group_numbers = np.where(
                group_numbers == -1,
                ngroups,
                group_numbers
            )
        else:
            integration_numbers = np.where(
                group_numbers == 0,
                integration_numbers - 1,
                integration_numbers
            )
            group_numbers = np.where(
                group_numbers == 0,
                ngroups,
                group_numbers
            )
        # Store new values, skip first, add last
        groups_df['end_group_number'] = np.append(group_numbers[1:], ngroups)
        groups_df['end_integration_number'] = np.append(integration_numbers[1:], nints)

        # ----- Compute times according to formula -----

        groups_df, all_group_end_times = compute_group_end_times(
            groups_df, ngroups, nints,
            nframes, tframe, groupgap, nresets,
            drpfrms3, nresetrows,
            offset=0
        )

        # ----- Look for SC Clock Adjustments -----

        # Find last Adjustments before and first Adjustments after
        scc_adj_bef = pd.to_datetime(
            scc_adj_df[scc_adj_df['end_time'] < date_beg]['end_time']
            .values[-1]
        )
        scc_adj_bef2 = pd.to_datetime(
            scc_adj_df[scc_adj_df['end_time'] < date_beg]['end_time']
            .values[-2]
        )
        scc_adj_aft = pd.to_datetime(
            scc_adj_df[scc_adj_df['start_time'] > date_end]['start_time']
            .values[0]
        )
        scc_adj_aft2 = pd.to_datetime(
            scc_adj_df[scc_adj_df['start_time'] > date_end]['start_time']
            .values[1]
        )

        # Find out if there was a SC Clock adjustment during the visit, but
        # include at least one, the first after
        sel_scc_adj_df = scc_adj_df[
            (scc_adj_df['end_time'] > scc_adj_bef2)
            & (scc_adj_df['start_time'] < scc_adj_aft2)
        ].copy()

        # Compute MJD
        sel_scc_adj_df['start_mjd'] = (pd.to_datetime(
            sel_scc_adj_df['start_time']) - pd.Timestamp('1970-01-01')
        ) / pd.Timedelta('1D')
        sel_scc_adj_df['end_mjd'] = (pd.to_datetime(
            sel_scc_adj_df['end_time']) - pd.Timestamp('1970-01-01')
        ) / pd.Timedelta('1D')

        # ----- Fetch SC Clock times -----

        # Fetch SC clock times from last adjustment before the visit to second
        # adjustment after the visit, trimmed later to first adjustment after
        scc_df = fetch_scclock(scc_adj_bef2, scc_adj_aft2)
        # Compute MJD
        scc_df['mjd'] = (
            pd.to_datetime(scc_df['time']) - pd.Timestamp('1970-01-01')
        ) / pd.Timedelta('1D')
        scc_df['diff_seconds'] = scc_df['value'] / 1e6
        # Identify contact of last adjustment
        scc_df['contact'] = (scc_df['timedelta'] > 3600).cumsum()
        first_contact = scc_df.loc[
            scc_df['time'].searchsorted(scc_adj_bef) - 1, 'contact']
        last_contact = scc_df.loc[
            scc_df['time'].searchsorted(scc_adj_aft) - 1, 'contact']
        # Only keep up to this contact, included
        scc_df = scc_df[
            scc_df['contact'].between(first_contact, last_contact)]

        # ----- Model SC Clock times -----
        # Fit each contact as one piece
        bestfit = model_scclock_each_contact(
            scc_df, sel_scc_adj_df, date_beg, date_end)

        # Fit the whole drift as one piece
        # bestfit = model_scclock_between_adj(
        #     scc_df, sel_scc_adj_df, date_beg, date_end)

        # ----- Apply fit to GROUP/INT_TIMES tables -----
        fig, axs = plt.subplots(nrows=2, ncols=1,
                               sharex=True, height_ratios=[2, 1])
        # show difference between calculated and tabulated GROUP
        axs[0].plot(pd.to_datetime(groups_df['group_end_time']),
                    groups_df['diff_group_end_time'],
                    'C0,')
        # apply correction
        xs = groups_df['mjd']
        ys = groups_df['diff_group_end_time']
        groups_df['corr_diff_group_end_time'] = apply_correction(xs, ys, bestfit)
        axs[0].plot(pd.to_datetime(groups_df['group_end_time']),
                    groups_df['corr_diff_group_end_time'],
                    'C1,')
        # labels and stuff
        axs[0].set_ylabel('Time difference (s)')
        axs[0].xaxis.set_major_locator(locator)
        axs[0].xaxis.set_major_formatter(formatter)

        # ----- Now find the best offset per integration -----

        # Convert end_integration_number, end_group_number into float position
        int_xs = (
                groups_df['end_integration_number']
                + (groups_df['end_group_number'] - 1) / ngroups)
        groups_df['end_integration_pos'] = int_xs
        # Do linear fit
        int_ys = groups_df['corr_diff_group_end_time'].values
        int_model = models.Linear1D(slope=1e-3)
        int_func = lin_fitter(int_model, int_xs, int_ys)
        # Show fit
        axs[0].plot(pd.to_datetime(groups_df['group_end_time']),
                    int_func(int_xs), 'k:')
        # Apply and show
        groups_df['corr_diff_group_end_time'] = (
            groups_df['corr_diff_group_end_time'] - int_func(int_xs))
        axs[1].plot(pd.to_datetime(groups_df['group_end_time']),
                groups_df['corr_diff_group_end_time'],
                'C2,')
        # Show +/- 32ms
        [axs[1].axhline(v, color='k', linestyle='--', alpha=0.5)
         for v in [0.032, -0.032]]

        # TODO: this correction should be applied to the calculated times though

        # TODO: recompute all end_group_times


        # Legend
        legend_elements = [
            Patch(facecolor='C0', edgecolor='C0', label='SC - Calculated'),
            Patch(facecolor='C1', edgecolor='C1',
                  label='SC Clock Corrected'),
            Line2D([0], [0], color='k', ls=':', label='Fit to detector correction',
                   alpha=0.5),
            Patch(facecolor='C2', edgecolor='C2',
                  label='Detector Corrected'),
        ]
        axs[0].legend(handles=legend_elements, loc='lower right')

        plt.show()

        breakpoint()

    return bestfit


def apply_correction(mjds, values, correction):
    new_values = values.copy()
    # Loop over components
    ncomp = len(correction['model'])
    for comp in range(ncomp):
        # Select model
        from_mjd = correction['from_mjd'][comp]
        to_mjd = correction['to_mjd'][comp]
        model = correction['model'][comp]
        # Select range
        mask = mjds >= from_mjd
        if to_mjd is not None:
            mask = (mjds <= to_mjd) & (mjds >= from_mjd)
        # Subtract model where needed
        new_values[mask] = new_values[mask] - model(mjds[mask])

    return new_values


def compute_int_gap_time(nresetrows, bkgd_row_reset_dur, nresets, tframe, drpfrms3, offset=1e-3):
    int_gap_time = (nresetrows * bkgd_row_reset_dur) \
                   + (nresets * tframe) \
                   + (drpfrms3 * tframe)

    return int_gap_time + offset


def compute_group_end_times(df, ngroups, nints,
                            nframes, tframe, groupgap, nresets, drpfrms3, nresetrows, offset=1e-3):
    # All arguments are those found in the header of the FITS file except the
    # 10us which we let free to vary: we want to figure out

    # Determine how many total groups there are in this exposure
    tot_grps = ngroups * nints
    # Calculate the duration of a single group
    grp_duration = nframes * tframe
    # Calculate the time between groups
    grp_gap_time = groupgap * tframe
    # Calculate background row reset duration
    bkgd_row_reset_dur = 10e-6
    # Calculate the gap between integrations
    int_gap_time = compute_int_gap_time(
        nresetrows, bkgd_row_reset_dur, nresets, tframe, drpfrms3, offset)

    # Obtain final group end time, convert to datetime object
    group_end_datetime = pd.to_datetime(df['group_end_time'].iloc[-1])

    # Recursively calculate all group times backwards from the last entry
    all_group_end_times = []
    all_grp_nums = []
    all_int_nums = []
    # Make lists for entries that are in the existing table, starting from last
    new_group_end_times = [df['group_end_time'].iloc[-1]]
    # Loop through the total number of groups, starting with the final packets group_end_time
    # to determine the group start and end times for each group in each integration
    grp_num = ngroups
    int_num = nints
    for i in range(1, tot_grps):
        # If we're at the beginning of an integration, the grp_time is longer
        if (i % ngroups) == 0:
            grp_time = grp_duration + int_gap_time
            grp_num = ngroups
            int_num -= 1
        # Normal group time between each group within an integration
        else:
            grp_time = grp_duration + grp_gap_time
            grp_num -= 1

        # Calculate times
        group_end_datetime = group_end_datetime - timedelta(seconds=grp_time)
        # Store all times for model
        all_group_end_times.append(group_end_datetime.strftime(dt_format))
        all_grp_nums.append(grp_num)
        all_int_nums.append(int_num)
        # Add new times if the old record has entry for (int_num, grp_num)
        if len(df.loc[(df['end_group_number'] == grp_num)
                      & (df['end_integration_number'] == int_num)]) == 1:
            new_group_end_times.append(group_end_datetime.strftime(dt_format))

    # Add new column with calculated group end times
    df['new_group_end_time'] = np.flip(new_group_end_times)

    # Compute difference NEW - OLD
    df['diff_group_end_time'] = (
        pd.to_datetime(df['group_end_time'])
        - pd.to_datetime(df['new_group_end_time'])
    ) / timedelta(seconds=1)

    return df, all_group_end_times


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


def model_scclock_each_contact(scc_df, sel_scc_adj_df, date_beg, date_end):
    # Make copy of SC Clock dataframe
    this_scc_df = scc_df.copy()

    # Correction to be applied back to times
    correction_start_mjd = []
    correction_end_mjd = []
    correction_model = []

    # 1. if there are any Adjustment in the time period, take them out
    n_adj = len(sel_scc_adj_df)
    if n_adj > 0:
        # loop over Adjustments
        for i in range(n_adj):
            # Get start, end, and amplitude of Adjustment
            row = sel_scc_adj_df.iloc[i]
            from_mjd = row['start_mjd']
            to_mjd = row['end_mjd']
            amplitude = row['clock_adjust_ms']

            # Define model for Adjustment as applied (in seconds)
            adj_model = models.Linear1D(
                slope=amplitude * 1e-3 / (to_mjd - from_mjd),
                intercept=-amplitude * 1e-3 / (to_mjd - from_mjd) * from_mjd)

            # Select data points in SC Clock during that Adjustment
            scc_adj_values = this_scc_df[
                (this_scc_df['mjd'] >= from_mjd)
                & (this_scc_df['mjd'] <= to_mjd)]['diff_seconds']
            scc_adj_mjds = this_scc_df[
                (this_scc_df['mjd'] >= from_mjd)
                & (this_scc_df['mjd'] <= to_mjd)]['mjd']

            # Take out Adjustment model
            new_scc_adj_values = scc_adj_values - adj_model(scc_adj_mjds)
            this_scc_df.loc[
                (this_scc_df['mjd'] >= from_mjd)
                & (this_scc_df['mjd'] <= to_mjd), 'diff_seconds'] = new_scc_adj_values

            # Save correction
            correction_start_mjd.append(from_mjd)
            correction_end_mjd.append(to_mjd)
            correction_model.append(adj_model)

            # Select data points in SC Clock after that Adjustment
            scc_values = this_scc_df[
                this_scc_df['mjd'] > to_mjd]['diff_seconds']

            # Add back Adjustment amplitude
            new_scc_values = scc_values - amplitude * 1e-3
            this_scc_df.loc[
                this_scc_df['mjd'] > to_mjd, 'diff_seconds'] = new_scc_values

            # Save correction
            correction_start_mjd.append(to_mjd)
            correction_end_mjd.append(None)
            correction_model.append(Const1D(amplitude * 1e-3))

        # TODO: we need to save the info for each Adjustment as we'll need to
        #  apply the correction to the GROUP and INT_TIMES tables as well

    # 2. Model each contact as a Linear1D or Poly1D of low order
    # - identify new contact when timedelta > 3600s (not critical to identify
    # real contacts)
    this_scc_df['contact'] = (this_scc_df['timedelta'] > 3600).cumsum()
    contacts = this_scc_df['contact'].unique()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(scc_df['time'], scc_df['diff_seconds'],
            'C0,', alpha=.5)
    ax.plot(this_scc_df['time'], this_scc_df['diff_seconds'],
            'C1,', alpha=.5)
    ax.set_ylabel('SC Clock Difference (s)')

    # - show Adjustments
    ylim = ax.get_ylim()
    [ax.axvline(v, color='k', ls=':', alpha=.5)
     for v in sel_scc_adj_df['start_time'].values]

    # - model whole trend as Linear1d for an initial guess of each contact
    whole_x = this_scc_df['mjd']
    whole_y = this_scc_df['diff_seconds']
    whole_model = models.Linear1D(slope=0.5e-6 * 3600 * 24)
    whole_func = lin_fitter(whole_model, whole_x, whole_y)
    ax.plot(this_scc_df['time'], whole_func(whole_x), 'C1:')

    # - now do each contact
    sm_slopes = []
    slopes = []
    xs = []
    ys = []
    for contact in contacts:
        # select contact data
        sel_scc_df = this_scc_df[this_scc_df['contact'] == contact]
        # model with a Linear1D
        x = sel_scc_df['mjd']
        y = sel_scc_df['diff_seconds']
        lin_model = models.Linear1D(slope=whole_func.slope.value)
        lin_func = lin_fitter(lin_model, x, y)

        # trying after smoothing the data
        sel_scc_df['rolling_mean'] = sel_scc_df['diff_seconds']\
            .rolling(window=20).mean()
        sm_y = sel_scc_df['rolling_mean']
        sm_lin_func = lin_fitter(lin_model, x, sm_y)
        ax.plot(x, sm_y, 'r,', alpha=.2)

        print()
        print(contact)
        print(f'slope: {lin_func.slope}, intercept: {lin_func.intercept}')
        print(f'sm_slope: {sm_lin_func.slope}, sm_intercept: {sm_lin_func.intercept}')

        ax.plot(sel_scc_df['time'], lin_func(x), 'r')
        ax.plot(sel_scc_df['time'], sm_lin_func(x), 'k')

        # Represent each contact with one average point
        contact_x = np.mean(x)
        contact_y = np.mean(y)
        contact_time = (pd.Timestamp('1970-01-01')
                        + contact_x * timedelta(days=1))
        ax.plot(contact_time, contact_y, 'k+')

        # Gather all slopes, Xs, and Ys
        sm_slopes.append(sm_lin_func.slope.value)
        slopes.append(lin_func.slope.value)
        xs.append(contact_x)
        ys.append(contact_y)

    # interpolate given coordinates and slopes
    f = CubicHermiteSpline(xs, ys, slopes)
    out_xs = np.linspace(xs[0], xs[-1], 200)
    out_ys = f(out_xs)  # values
    ax.plot(out_xs, out_ys, 'r:')

    # Apply spline correction
    corr_ys = this_scc_df['diff_seconds'] - f(this_scc_df['mjd'])
    ax.plot(this_scc_df['time'], corr_ys - 0.132, 'C4,', alpha=0.5)
    [ax.axhline(v - 0.132, color='k', ls='--', alpha=.5)
     for v in [-0.032, 0.032]]

    # Save correction
    correction_start_mjd.append(this_scc_df['mjd'].min())
    correction_end_mjd.append(this_scc_df['mjd'].max())
    correction_model.append(f)

    # Legend
    legend_elements = [
        Patch(facecolor='C0', edgecolor='C0', label='Raw Data'),
        Line2D([0], [0], color='k', ls=':', label='Clock Adjustments', alpha=0.5),
        Patch(facecolor='C1', edgecolor='C1', label='Adjustment Corrected'),
        Line2D([0], [0], color='C1', ls=':', label='Linear Fit'),
        Patch(facecolor='r', edgecolor='r', label='Adjustment Corrected, Smoothed'),
        Line2D([0], [0], color='r', ls=':', label='Spline Fit'),
    ]
    ax.legend(handles=legend_elements, loc='upper left')

    plt.show()

    # Return correction
    return {'from_mjd': correction_start_mjd,
            'to_mjd': correction_end_mjd,
            'model': correction_model}


def model_scclock_between_adj(scc_df, sel_scc_adj_df, date_beg, date_end):
    # from beginning to end, model in pieces, broken at each adjustment
    n_pieces = 1 + 2 * len(sel_scc_adj_df)
    n_adj = len(sel_scc_adj_df)
    # breaks
    breaks = [scc_df['mjd'].min()]
    [breaks.append(v) for v in np.sort(np.concat([sel_scc_adj_df['start_mjd'].values,
                                sel_scc_adj_df['end_mjd'].values]))]
    breaks.append(scc_df['mjd'].max())
    print(breaks)
    # fit with a piecewise model
    piecewise_model = make_piecewise_model_between_adj(
        xbreaks=breaks
    )
    piecefunc = nonlin_fitter(piecewise_model, scc_df['mjd'],
                       1e3 * scc_df['diff_seconds'])

    print(piecewise_model(breaks))

    # ----- Plot for debug -----

    # quick plot
    fig, ax = plt.subplots()
    # data
    ax.plot(scc_df['time'], 1e3 * scc_df['diff_seconds'],
            '+', alpha=0.75, label='SC Clock Data')
    # initial guess
    ax.plot(scc_df['time'], piecewise_model(scc_df['mjd']), label='Guess')
    # fit
    ax.plot(scc_df['time'], piecefunc(scc_df['mjd']), label='Fit')
    ylim = ax.get_ylim()
    # data - fit, shifted by 100ms to make it easier to see
    ax.plot(scc_df['time'], 1e3 * scc_df['diff_seconds'] - piecefunc(scc_df['mjd']) - 100,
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
    ax.hlines([-132., -68.], xlim[0], xlim[1],
              color='black', linestyle='dashed', alpha=0.25)
    ax.legend()
    ax.set_ylabel('SC Clock Discrepancy (ms)')
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.set_ylim(-200, 200)

    plt.show()

    return piecefunc


class StepUp1D(Fittable1DModel):
    """
    One dimensional Step model: going from 0 to some positive arbitrary value.

    Parameters
    ----------
    amplitude : float
        Amplitude A
    x_0 : float
        Position of the Step function

    See Also
    --------
    Box1D

    Notes
    -----
    Model formula:

      .. math::

            f(x) = \\left \\{
                     \\begin{array}{ll}
                       A & : x > x_0 \\\\
                       0 & : \\text{else}
                     \\end{array}
                   \\right.

    Examples
    --------
    .. plot::
        :include-source:

        import numpy as np
        import matplotlib.pyplot as plt

        from astropy.modeling.models import Box1D

        plt.figure()
        s1 = Step1D()
        r = np.arange(-5, 5, .01)

        for factor in range(-4, 4, 2):
            s1.amplitude = factor
            plt.plot(r, s1(r), color=str(0.25 * factor), lw=2)

        plt.axis([-5, 5, -5, 5])
        plt.show()
    """

    amplitude = Parameter(default=1, description="Amplitude A", mag=True)
    x_0 = Parameter(default=0, description="Position of step function")

    @staticmethod
    def evaluate(x, amplitude, x_0):
        """One dimensional Step model function."""
        out = np.where(x > x_0, amplitude, 0)
        return out


class StepDown1D(Fittable1DModel):
    """
    One dimensional Step model: going from some positive arbitrary value to 0.

    Parameters
    ----------
    amplitude : float
        Amplitude A
    x_0 : float
        Position of the Step function

    See Also
    --------
    Box1D

    Notes
    -----
    Model formula:

      .. math::

            f(x) = \\left \\{
                     \\begin{array}{ll}
                       A & : x < x_0 \\\\
                       0 & : \\text{else}
                     \\end{array}
                   \\right.

    Examples
    --------
    .. plot::
        :include-source:

        import numpy as np
        import matplotlib.pyplot as plt

        from astropy.modeling.models import Box1D

        plt.figure()
        s1 = Step1D()
        r = np.arange(-5, 5, .01)

        for factor in range(-4, 4, 2):
            s1.amplitude = factor
            plt.plot(r, s1(r), color=str(0.25 * factor), lw=2)

        plt.axis([-5, 5, -5, 5])
        plt.show()
    """

    amplitude = Parameter(default=1, description="Amplitude A", mag=True)
    x_0 = Parameter(default=0, description="Position of step function")

    @staticmethod
    def evaluate(x, amplitude, x_0):
        """One dimensional Step model function."""
        out = np.where(x < x_0, amplitude, 0)
        return out


def make_piecewise_model_between_adj(xbreaks):
    """
    Create a continuous piecewise Astropy model with fixed breakpoints.
    Parameters
    ----------
    breaks : array-like
        Sorted breakpoint locations.

    Returns
    -------
    Piecewise : Fittable1DModel subclass

    Examples
    -------
    TBD
    """

    nbreaks = len(xbreaks)
    assert nbreaks % 2 == 0, "There should be an even number of breaks."

    # --- Leftmost Drift
    # Step1D to make a step down
    stepleft_mod = StepDown1D(x_0=xbreaks[1])
    stepleft_mod.amplitude.fixed = True
    stepleft_mod.x_0.fixed = True
    # drift is polynomial
    c0 = - xbreaks[0] * drift_ms_per_day
    polyleft_mod = models.Polynomial1D(
        n_poly, c0=c0, c1=drift_ms_per_day)
    print("First drift")
    print(polyleft_mod)
    print(f'Discrepancy at first measurement: {polyleft_mod(xbreaks[0])} ms')
    print(f'Discrepancy at first adjustment: {polyleft_mod(xbreaks[1])} ms')

    # combine
    driftleft_mod = stepleft_mod * polyleft_mod

    # --- Leftmost Adjustment
    # for the boundaries, rely on Box1D as a multiplier to the actual model
    box_mod = models.Box1D(1,
                           x_0=(xbreaks[1] + xbreaks[2]) / 2,
                           width=(xbreaks[2] - xbreaks[1]))
    box_mod.width.fixed = True
    box_mod.x_0.fixed = True
    # adjustment is always a Linear1D (typical Adjustment is 90ms)
    lin_mod = models.Linear1D(slope=-90/(xbreaks[2] - xbreaks[1]),
                              intercept=90/(xbreaks[2] - xbreaks[1])*xbreaks[2])
    # boxed adjustment
    adj_mod = box_mod * lin_mod

    print("First adjustment")
    print(lin_mod)
    print(f'Discrepancy at tie: {adj_mod(xbreaks[1])} ms')
    print(f'Discrepancy after first adjustment: {adj_mod(xbreaks[2])} ms')

    # store all models in list
    all_models = [driftleft_mod.copy(), adj_mod.copy()]

    # for all following pieces, if more than 2 breaks
    if len(xbreaks) > 4:
        for x2, x3, x4 in zip(xbreaks[2:-2], xbreaks[3:-1], xbreaks[4:]):
            # first a Boxed Drift model
            driftbox_mod = models.Box1D(1,
                                        x_0=(x2 + x3) / 2,
                                        width=(x3 - x2))
            driftbox_mod.width.fixed = True
            driftbox_mod.x_0.fixed = True
            c0 = - x2 * drift_ms_per_day
            driftpoly_mod = models.Polynomial1D(
                n_poly, c0=c0, c1=drift_ms_per_day)
            drift_mod = driftbox_mod * driftpoly_mod

            # append model
            all_models.append(drift_mod.copy())

            # then the Boxed Adjustment
            adjbox_mod = models.Box1D(1,
                                      x_0=(x3 + x4) / 2,
                                      width=(x4 - x3))
            adjbox_mod.width.fixed = True
            adjbox_mod.x_0.fixed = True
            adjlin_mod = models.Linear1D(slope=-.1, intercept=0)
            adj_mod = adjbox_mod * adjlin_mod

            # append model
            all_models.append(adj_mod.copy())

    # --- Rightmost Drift
    # for rightmost pieces, use Step1D to make a step up
    stepright_mod = StepUp1D(x_0=xbreaks[-2])
    stepright_mod.amplitude.fixed = True
    stepright_mod.x_0.fixed = True
    c0 = - xbreaks[-2] * drift_ms_per_day
    polyright_mod = models.Polynomial1D(
        n_poly, c0=c0, c1=drift_ms_per_day)
    driftright_mod = stepright_mod * polyright_mod

    # append model
    all_models.append(driftright_mod.copy())

    # --- Combine all models
    full_model = all_models[0]
    for model in all_models[1:]:
        full_model = full_model + model

    # --- Make function continuous
    print('\n Making function continuous ...')
    for n in range(1, nbreaks - 1):
        if n % 2 == 1:
            # Tie Adjustment's intercept_(2n+1) to Drift's ci_(2n-1))
            int_name = "intercept_" + str(2 * n + 1)
            slo_name = "slope_" + str(2 * n + 1)
            poly_index = 2 * n - 1

            def tie_intercept(m, p=poly_index):
                poly_val = sum(
                    [getattr(m, f"c{k}_{p}").value * xbreaks[n] ** k
                     for k in range(n_poly + 1)]
                )
                return poly_val - getattr(full_model, slo_name) * xbreaks[n]
            getattr(full_model, int_name).tied = tie_intercept
            # Change initial guess value
            getattr(full_model, int_name).value = tie_intercept(full_model)
            print(f'This parameter is now tied: {int_name}')

        else:
            # Tie c0_(2n+1) with slope_(2n-1) and intercept_(2n-1)
            int_name = "intercept_" + str(2 * n - 1)
            slo_name = "slope_" + str(2 * n - 1)
            poly_index = 2 * n + 1
            c0_name = "c0_" + str(2 * n + 1)

            def tie_c0(m, p=poly_index):
                adj_val = (getattr(full_model, int_name)
                           + getattr(full_model, slo_name) * xbreaks[n])
                poly_val_no_c0 = sum(
                    [getattr(m, f"c{k}_{p}").value * xbreaks[n] ** k
                     for k in range(1, n_poly + 1)]
                )
                return adj_val - poly_val_no_c0
            getattr(full_model, c0_name).tied = tie_c0
            # Change initial guess value
            getattr(full_model, c0_name).value = tie_c0(full_model)
            print(f'This parameter is now tied: {c0_name}')

    # TODO: make sure starting values are also making the function continuous?

    print("\nFirst drift")
    print(f'Discrepancy at first measurement: {full_model(xbreaks[0])} ms')
    print(f'Discrepancy at first adjustment: {full_model(xbreaks[1])} ms')
    print("First adjustment")
    print(f'Discrepancy at tie: {full_model(xbreaks[1])} ms')
    print(f'Discrepancy after first adjustment: {full_model(xbreaks[2])} ms')
    print("Third drift")
    print(f'Discrepancy at tie: {full_model(xbreaks[2])} ms')
    print(f'Discrepancy at last measurement: {full_model(xbreaks[3])} ms')

    breakpoint()

    return full_model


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

for fits_fn in fits_fns:
    # if 'jw05177001001_04102_00001' in fits_fn.name:
    # if ('jw02454' in fits_fn.name) & ('ALLSEG' in fits_fn.name):
    # if ('jw01729' in fits_fn.name) & ('seg' not in fits_fn.name):
    # if ('jw03838001001_' in fits_fn.name) & ('seg' not in fits_fn.name):
    if ('jw04008' in fits_fn.name) & ('nrs' in fits_fn.name) & ('seg' not in fits_fn.name):
    # if ('jw02334' in fits_fn.name) & ('nrs' in fits_fn.name) & ('seg' not in fits_fn.name):
    # if ('2457' in fits_fn.name) & ('nrs' in fits_fn.name):
    # if ('jw01373' in fits_fn.name) & ('nrc' in fits_fn.name):
        bestfit = correct_times(fits_fn, scc_adj_df)
