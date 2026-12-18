# Check times from GROUP and INT_TIMES table with new algorithm do not differ
# too much from old algorithm
import sys

from astropy.io import fits
from datetime import datetime, timedelta
from get_engdb import get_telem
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize_scalar
import sqlite3

dt_format = "%Y-%m-%dT%H:%M:%S.%f"

# ===== MAIN FUNCTIONS ========================================================

def compare_times(fits_fn):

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
        if 'seg' in str(fits_fn):
            print('This code should not be used on segmented files')
            sys.exit()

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

        # ----- Fetch SC clock drift telemetry -----

        # define mnemonic and start/end
        mnemonics = [("FGDP_SCTA_OFFSET_D", True)]
        visits = [{"start_time": date_beg, "end_time": date_end}]
        # execute query, increasing time window if needed
        sc_clock_df = get_telem(mnemonics, visits)
        if sc_clock_df.empty:
            print('No telemetry data found: increasing time window ...')
            new_date_beg = date_beg
            new_date_end = date_end
            # get data before the observation
            while True:
                new_date_beg = (
                        pd.to_datetime(new_date_beg) - timedelta(hours=12)) \
                    .strftime(dt_format)
                visits = [{"start_time": new_date_beg,
                           "end_time": date_end}]
                sc_clock_df = get_telem(mnemonics, visits)
                if len(sc_clock_df) > 0:
                    break
            # get data after the observation
            while True:
                new_date_end = (
                        pd.to_datetime(new_date_end) + timedelta(hours=12)) \
                    .strftime(dt_format)
                visits = [{"start_time": date_beg,
                           "end_time": new_date_end}]
                sc_clock_df = get_telem(mnemonics, visits)
                if len(sc_clock_df) > 0:
                    break
            # now fetch TLM in the new time window
            visits = [{"start_time": new_date_beg,
                       "end_time": new_date_end}]
            sc_clock_df = get_telem(mnemonics, visits)

        # define expected results for optimizer
        expected = sc_clock_df['value'].values / 1e6

        # ----- Optimize JWSTSDP code to match SC clock drift -----

        best_dict = {'metric': np.inf,
                     'value': None, 'df': None, 'overlap_values': None}

        def objective(offset):
            # compute new group end times with a free offset parameter
            tmp_df = compute_group_end_times(
                groups_df, ngroups, nints,
                nframes, tframe, groupgap, nresets,
                drpfrms3, nresetrows,
                offset=offset
            )
            # interpolate old minus new group end times onto SC clock times
            predicted = np.interp(pd.to_datetime(sc_clock_df['time']),
                                 pd.to_datetime(tmp_df['new_group_end_time']),
                                 tmp_df['diff_group_end_time'])
            # correct for SC clock to ground error
            y_offset = np.mean(expected) - np.mean(predicted)
            predicted += y_offset

            # TODO: handle cases where there is no TLM during the observation,
            #  therefore no overlap ... we would need to do some extrapolation
            #  or modeling instead

            # apply correction to DF times as well
            tmp_df['new_group_end_time'] = pd.to_datetime(
                tmp_df['new_group_end_time']) + timedelta(seconds=y_offset)
            tmp_df['diff_group_end_time'] = (tmp_df['diff_group_end_time']
                                             + y_offset)

            # convert offset into the "10us" parameter
            ten_us = (offset - 0.9512e-3) / nresetrows + 10e-6

            # compute metric of success
            metric_of_success = np.mean((predicted - expected) ** 2)

            # plot
            fig, ax = plt.subplots(layout='constrained', figsize=(10, 6))
            ax.plot(pd.to_datetime(tmp_df['group_end_time']),
                    tmp_df['diff_group_end_time'] * 1e3,
                    'k+:', label='(OLD - NEW) after correction')
            ax.plot(sc_clock_df['time'],
                    predicted * 1e3,
                    'g+:')
            # overplot SC clock to ground difference
            ax.plot(sc_clock_df['time'],
                    sc_clock_df['value'] / 1e3,
                    'r.', alpha=0.5, label='SC clock to ground difference')
            # labels and stuff
            ax.set_ylabel('Time difference (ms)')
            ax.set_xlabel('Date')
            fig.suptitle(fits_fn.name + f' - MoS = {metric_of_success:5.3g}')
            ax.set_title(f'IntGapTime offset = {offset*1e3:5.3g}ms  -  OR  -  0.9512ms overhead and TSAMPLE = {ten_us*1e6:5.3g}us')
            ax.grid()
            plt.legend()
            plt.show()

            # update best resul
            if metric_of_success < best_dict['metric']:
                best_dict.update(metric=metric_of_success,
                                 value=offset,
                                 df=tmp_df.copy(),
                                 overlap_values=predicted)

            # return metric of success
            return metric_of_success

        # optimize
        result = minimize_scalar(
            objective,
            bounds=(-1e-2, 1e-2),
            method='bounded'
        )
        # assuming the overhead from Eddie: 0.9512ms
        best_10us = (result.x - 0.9512e-3) / nresetrows + 10e-6
        print(f'\nBest offset in int_gap_time = {result.x:5.3g}s, '
              f'which converts into a "10us" = {best_10us*1e6:5.3g}us')

        # Update groups_df with optimized solution
        groups_df = best_dict['df'].copy()
        overlap_values = best_dict['overlap_values']

        # Check if any difference is greater than 64ms
        n_discr = np.sum(groups_df['diff_group_end_time'].abs() > 64e-3)
        avg_discr = np.mean(groups_df['diff_group_end_time'])
        max_discr = np.max(np.abs(groups_df['diff_group_end_time']))

        # Check if any difference is greater than 64ms after offset correction
        # n_discr_corr = np.sum(groups_df['corr_diff_group_end_time'].abs() > 64e-3)
        # avg_discr_corr = np.mean(groups_df['corr_diff_group_end_time'])
        # max_discr_corr = np.max(np.abs(groups_df['corr_diff_group_end_time']))

        # Print results on screen for now
        print(f'{fits_fn}, {readpatt}, {subarray},'
              f' {n_discr / len(groups_rec)*100:.1f}%,'
              f' {avg_discr:.5f}, {max_discr:.5f}',)
              # f' ---> {n_discr_corr / len(groups_rec)*100:.1f}%,'
              # f' {avg_discr_corr:.5f}, {max_discr_corr:.5f}')

        # ===== "Total" duration
        old_duration = (
            pd.to_datetime(groups_df['group_end_time'].iloc[-1])
            - pd.to_datetime(groups_df['group_end_time'].iloc[0])
        ) / timedelta(seconds=1)
        new_duration = (
            pd.to_datetime(groups_df['new_group_end_time'].iloc[-1])
            - pd.to_datetime(groups_df['new_group_end_time'].iloc[0])
        ) / timedelta(seconds=1)
        if new_duration != old_duration:
            print(f'Old duration: {old_duration:.5f}s,'
                  f' New duration: {new_duration:.5f}s,'
                  f' Old - New duration: {old_duration - new_duration:.5f}s')


        # ===== TODO: rebuild the INT_TIMES table with a model

        # Offset all new times for model
        # all_group_end_times = (groups_df['new_group_end_time'].values
        #                        - timedelta(seconds=avg_discr))

        # Then we have a model of the times, from which we can extract those
        # for each integration and build the INT_TIMES table
        # new_int_end_times = []

        # === DEBUG section ===

        # compute time deltas between entries in OLD table
        deltas = (
            pd.to_datetime(groups_df['group_end_time'])
            - pd.to_datetime(groups_df['group_end_time'].shift())
        ) / timedelta(seconds=1)
        # compute time deltas between entries in NEW table
        new_deltas = (
            pd.to_datetime(groups_df['new_group_end_time'])
            - pd.to_datetime(groups_df['new_group_end_time'].shift())
        ) / timedelta(seconds=1)

        # Show time difference between calculation and GROUP table
        fig, ax = plt.subplots(layout='constrained', figsize=(10, 6))
        ax.plot(pd.to_datetime(groups_df['group_end_time']),
                groups_df['diff_group_end_time'] * 1e3,
                'k+:', label='(OLD - NEW) after correction')
        ax.plot(sc_clock_df['time'],
                overlap_values * 1e3,
                'g+:')
        # overplot SC clock to ground difference
        ax.plot(sc_clock_df['time'],
                sc_clock_df['value'] / 1e3,
                 'r.', alpha=0.5, label='SC clock to ground difference')
        # labels and stuff
        ax.set_ylabel('Time (ms)')
        ax.set_xlabel('Date')
        fig.suptitle(fits_fn.name)
        ax.set_title(f'IntGapTime offset = {result.x * 1e3:5.3g}ms  -  OR  -  '
                     f'0.9512ms overhead and TSAMPLE = {best_10us * 1e6:5.3g}us')
        ax.grid()
        plt.legend()
        plt.savefig('plots/' + fits_fn.name.replace('.fits', '.pdf'),
                    bbox_inches='tight')
        plt.show()

        return old_duration, new_duration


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

    # Average discrepancy
    # avg_discr = np.mean(df['diff_group_end_time'])

    # Correct all times by average discrepancy to account for systematics
    # df['corr_diff_group_end_time'] = df['diff_group_end_time'] - avg_discr

    return df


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


# ===== EXECUTION =============================================================

all_nints = []
all_ngroups = []
all_cadences_min = []
all_cadences = []
all_cadences_max = []
all_obsids = []
all_tframes = []

all_new_durations = []
all_old_durations = []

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
    # if ('jw02334' in fits_fn.name) & ('nrs' in fits_fn.name) & ('seg' not in fits_fn.name):
    # if ('2457' in fits_fn.name) & ('nrs' in fits_fn.name):
    if ('jw01373' in fits_fn.name) & ('nrc' in fits_fn.name):
        old_d, new_d = compare_times(fits_fn)
