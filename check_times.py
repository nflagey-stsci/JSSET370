# Check times from GROUP table

import pandas as pd
from astropy.io import fits
from datetime import datetime
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy.optimize import curve_fit
import sqlite3


# Find all FITS files

fits_fns = sorted(Path('fitsfiles').glob('*fits'))


# ===== MAIN FUNCTIONS ========================================================

def parse_times(fits_fn, delete_data=False, verbose=False):

    # Open FITS
    with fits.open(fits_fn, mode='update') as fits_hdul:

        # Getting parameters from primary header
        NGROUPS = fits_hdul[0].header['NGROUPS']
        NFRAMES = fits_hdul[0].header['NFRAMES']
        NINTS = fits_hdul[0].header['NINTS']
        GROUPGAP = fits_hdul[0].header['GROUPGAP']
        NRESETS = fits_hdul[0].header['NRESETS']
        TFRAME = fits_hdul[0].header['TFRAME']
        DRPFRMS1 = fits_hdul[0].header['DRPFRMS1']
        DRPFRMS3 = fits_hdul[0].header['DRPFRMS3']
        NRSTSTRT = fits_hdul[0].header['NRSTSTRT']

        # Get numResetRows from db file
        nresetrows = get_num_reset_rows(
            instrume=fits_hdul[0].header['INSTRUME'],
            subarray=fits_hdul[0].header['SUBARRAY'],
            readpatt=fits_hdul[0].header['READPATT']
        )

        # Remove data so save disk space
        if delete_data:
            fits_hdul[0].data = [0]

        # Getting all info from GROUP table
        groups_rec = fits_hdul['GROUP'].data
        breakpoint()
        # Get first and last INT number
        first_int = min(groups_rec['integration_number'])
        last_int = max(groups_rec['integration_number'])
        nints_in_rec = last_int - first_int

        # We need at least two rows in the GROUP table
        if len(groups_rec) >= 2:
            # Frame index for each entry on the GROUP table
            frame_idx = []
            # total number of frames per integration
            # frames_per_int = NGROUPS * NFRAMES + (NGROUPS - 1) * GROUPGAP + NRESETS
            frames_per_int = NGROUPS * NFRAMES + (NGROUPS - 1) * GROUPGAP + DRPFRMS3 + NRESETS
            for i in range(len(groups_rec)):
                this_int = groups_rec[i]['integration_number']
                this_grp = groups_rec[i]['group_number']
                # compute index and add it to the list
                this_idx = ((this_int - 1) * frames_per_int
                            + this_grp * NFRAMES + (this_grp - 1) * GROUPGAP)
                # formula above confirmed with JV on 10/28/2026 by email
                frame_idx.append(this_idx)
            frame_idx = np.array(frame_idx)

            # Number of frames that the time difference is measuring
            dframe_idx = np.array(
                [a - b for a, b, in zip(frame_idx[1:], frame_idx[:-1])]
            )

            # Account for observations that cross midnight
            groups_rec['end_day'] = groups_rec['end_day'] - min(groups_rec['end_day'])

            # Compute differences between consecutive GROUP entries
            seconds = (groups_rec['end_day'].astype(float) * 24 * 3600
                       + groups_rec['end_milliseconds']/1e3
                       + groups_rec['end_submilliseconds']/1e6)
            diff_seconds = seconds[1:] - seconds[:-1]

            # Remove first row (no diff available) to avoid issues with NaN or 0
            new_groups_rec = np.delete(groups_rec, 0).copy()

            # Convert group_end_time to a Time
            group_end_times = np.array([datetime.fromisoformat(t)
                                        for t in new_groups_rec['group_end_time']])


            # Find clusters in a rudimentary way (sort values and find gaps)
            threshold = 1e-3  # splitting values separated by more than 1ms
            diff_seconds_s = np.sort(diff_seconds)
            gaps = np.diff(diff_seconds_s)
            splits = np.where(gaps > threshold)[0]
            # adding 0 and None to have all the splits
            splits = np.append(np.insert(splits + 1, 0, 0), None)
            # saving some parameters about each split
            split_counts = np.zeros(len(splits)-1)
            split_nframes = np.zeros(len(splits)-1)
            split_mins = np.zeros(len(splits)-1)
            split_maxs = np.zeros(len(splits)-1)
            split_means = np.zeros(len(splits)-1)
            for i, (beg, end) in enumerate(zip(splits[:-1], splits[1:])):
                # Select the difference values
                split_diff_seconds_s = diff_seconds_s[beg:end]
                split_count = end - beg if end is not None else len(diff_seconds) - beg
                split_counts[i] = split_count
                # Get some basic stats
                split_mean = np.mean(split_diff_seconds_s)
                split_means[i] = split_mean
                split_median = np.median(split_diff_seconds_s)
                split_min = min(split_diff_seconds_s)
                split_max = max(split_diff_seconds_s)
                split_mins[i] = split_min
                split_maxs[i] = split_max
                # Infer how many TFRAME this is equivalent to
                split_nframe = np.round(split_median / TFRAME).astype(int)
                split_nframes[i] = split_nframe
                # Display information
                if verbose:
                    print(f' === SPLIT {i+1} ===')
                    print(f'Count = {split_count}')
                    print(f' --> equivalent to {split_nframe} frames')
                    print(f'Mean (s) = {split_mean:.6f}'
                          f' --> {split_mean/split_nframe:.6f}')
                    print(f'Median (s) = {split_median:.6f}'
                          f' --> {split_median/split_nframe:.6f}')
                    print(f'Min (s) = {split_min:.6f}'
                          f' --> {split_min/split_nframe:.6f}')
                    print(f'Max (s) = {split_max:.6f}'
                          f' --> {split_max/split_nframe:.6f}')
                    print(f'Range (ms) = {(split_max - split_min)*1e3:.3f}'
                          f' --> {(split_max - split_min)*1e3/split_nframe:.6f}')


            # Compute properly averaged observed TFRAME
            mean_obs_tframe = (np.sum(split_means * split_counts)
                               / np.sum(split_counts * split_nframes))
            # Uncertainty of ±32ms on all GROUP times
            unc_obs_tframe = 32e-3 / np.sqrt(np.sum(split_counts))
            if verbose:
                print(f'\n=== MEAN OBSERVED TFRAME ===')
                print(f'Mean ± unc (s) = {mean_obs_tframe:.6f} ± {unc_obs_tframe:.6f}')


            # Associate each diff_second to the correct number of frames
            bins = np.insert(split_maxs, 0, 0)
            idx = np.digitize(diff_seconds, bins, right=True) - 1
            diff_nframes = np.where(
                (idx >= 0) & (idx < len(split_nframes)),
                split_nframes[idx],
                0.
            )

            # Figure out TFRAME as the total duration divided by nframes
            first_get = datetime.fromisoformat(groups_rec['group_end_time'][0])
            last_get = datetime.fromisoformat(groups_rec['group_end_time'][-1])
            first_time = seconds[0]
            last_time = seconds[-1]
            # Compute differences
            duration = last_time - first_time
            duration_get = last_get - first_get
            if verbose:
                print(f'\n === DURATION and TFRAME ===')
                print(f'(from end of first GROUP entry to end of last GROUP entry)')
                # Durations
                print(f' from group_end_time (s): {duration_get.total_seconds():.3f}')
                print(f' from sub/milliseconds (s): {duration:.6f}')
                print(f' ---> difference (ms):'
                      f' {(duration - duration_get.total_seconds())*1e3:.3f}')
            # How many frames?
            total_nframes = frame_idx[-1] - frame_idx[0]
            if verbose:
                print(f' First frame in GROUP record: {frame_idx[0]}')
                print(f' Last frame in GROUP record: {frame_idx[-1]}')
                print(f' ---> number of frames for that duration: {total_nframes}')
                # TFRAME
                print(f' TFRAME from header (s): {TFRAME}')
                print(f' ---> inferred TFRAME from group_end_time (s):'
                      f' {duration_get.total_seconds()/total_nframes:.6f}')
                print(f' ---> inferred TFRAME from sub/milliseconds (s):'
                      f' {duration/total_nframes:.6f}')

            # Compute last minus first with sampling uncertainty
            max_duration = duration + 64e-3 - nints_in_rec * nresetrows * 10e-6
            min_duration = duration - 64e-3 - nints_in_rec * nresetrows * 10e-6
            obs_tframe_range = [min_duration / total_nframes,
                                max_duration / total_nframes]
            # Empirical TFRAME range with uncertainty
            print(f' Cadence with sampling uncertainty (s) = '
                  f'{obs_tframe_range[0]:.6f} -- {obs_tframe_range[1]:.6f}')

            return (TFRAME, seconds, diff_seconds,
                    frame_idx, dframe_idx, diff_nframes, group_end_times,
                    NINTS, NGROUPS, obs_tframe_range, total_nframes)

        else:
            print(f'WARNING: not enough entries found in {fits_fn}')
            return None, None, None, None, None, None, None, None, None, None, None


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
        # print(f"NumResetRows query FAILED: {err}")
        raise
    finally:
        if prd_db:
            prd_db.close()

    return num_reset_rows


# ===== PLOT FUNCTIONS ========================================================

def plot_dtime_vs_time(group_end_times, diff_seconds):
    # Plot all differences with inset for zoom on first 10% values
    fig, ax = plt.subplots()
    ax.plot(group_end_times, diff_seconds, 'kx', alpha=0.1)
    # inset
    axins = ax.inset_axes(
        [0.5, 0.5, 0.47, 0.47],
        xlim=(group_end_times[0],
              group_end_times[int(len(group_end_times)/10)]),
        ylim=ax.get_ylim(),
        xticklabels=[], yticklabels=[])
    axins.plot(group_end_times, diff_seconds, 'kx', alpha=0.1)
    ax.indicate_inset_zoom(axins, edgecolor="cyan")
    # date axis formatting
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    # labels and stuff
    ax.set_xlabel('Group End Time')
    ax.set_ylabel(r'$\Delta$ between GROUP times (s)')
    plt.show()


def plot_cadence_vs_time(group_end_times, diff_seconds, diff_nframes):
    # Plot all normalized differences with inset for zoom on first 10% values
    fig, ax = plt.subplots()
    ax.plot(group_end_times, diff_seconds/diff_nframes, 'kx', alpha=0.25)
    # inset
    axins = ax.inset_axes(
        [0.5, 0.5, 0.47, 0.47],
        xlim=(group_end_times[0],
              group_end_times[int(len(group_end_times)/10)]),
        ylim=ax.get_ylim(),
        xticklabels=[], yticklabels=[])
    axins.plot(group_end_times, diff_seconds/diff_nframes, 'kx', alpha=0.1)
    ax.indicate_inset_zoom(axins, edgecolor="cyan")
    # date axis formatting
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    # labels and stuff
    ax.set_xlabel('Group End Time')
    ax.set_ylabel(r'Cadence from GROUP times (s)')
    plt.show()


def plot_linear_regression_vs_time(frame_idx, seconds,
                                   dframe_idx, diff_seconds):

    # Linear regression
    def line(x, m, b):
        return m*x + b

    # Time vs frame_idx
    popt, pcov = curve_fit(
        line, frame_idx, seconds - seconds[0],
        sigma=32e-3, absolute_sigma=True
    )
    m, b = popt
    m_err = np.sqrt(pcov[0, 0])
    b_err = np.sqrt(pcov[1, 1])
    print('\nLinear regression (time vs frame)')
    print(f'   slope = {m:.6f} ± {m_err:.6f}')
    print(f'   intercept = {b:.6f} ± {b_err:.6f}')
    # plot
    fig, ax = plt.subplots()
    ax.plot(frame_idx, seconds - seconds[0], 'kx', alpha=0.25)
    # labels and stuff
    ax.set_xlabel('Frame index')
    ax.set_ylabel('Time since end of first record (s)')
    plt.show()


    # Diff time vs frame_idx
    popt, pcov = curve_fit(
        line, frame_idx[1:], diff_seconds/dframe_idx,
        sigma=16e-3, absolute_sigma=True
    )
    m, b = popt
    m_err = np.sqrt(pcov[0, 0])
    b_err = np.sqrt(pcov[1, 1])
    print('\nLinear regression (time difference vs frame)')
    print(f'   slope = {m:.6f} ± {m_err:.6f}')
    print(f'   intercept = {b:.6f} ± {b_err:.6f}')
    # plot
    fig, ax = plt.subplots()
    ax.plot(frame_idx[1:], diff_seconds/dframe_idx, 'kx', alpha=0.25)
    # labels and stuff
    ax.set_xlabel('Frame index')
    ax.set_ylabel('Time difference with previous record (s)')
    plt.show()


# ===== EXECUTION =============================================================

all_nints = []
all_ngroups = []
all_cadences_min = []
all_cadences = []
all_cadences_max = []
all_obsids = []
all_tframes = []

for fits_fn in fits_fns:
    print(f'\nFITS file: {fits_fn}')
    (tframe, seconds, diff_seconds, frame_idx, dframe_idx,
     diff_nframes, group_end_times, nints, ngroups, cadences, tot_frames) = \
        parse_times(fits_fn, delete_data=False, verbose=False)
    if seconds is None:
        continue
    else:
        # assert nints*(ngroups+1) >= tot_frames
        all_obsids.append(str(fits_fn).split('jw')[1][:8])
        all_tframes.append(tframe)
        all_nints.append(nints)
        all_ngroups.append(ngroups)
        all_cadences_min.append(min(cadences))
        all_cadences_max.append(max(cadences))
        all_cadences.append(np.mean(cadences))

# plot_dtime_vs_time(group_end_times, diff_seconds)
# plot_cadence_vs_time(group_end_times, diff_seconds, diff_nframes)
# plot_linear_regression_vs_time(frame_idx, seconds, dframe_idx, diff_seconds)

df = pd.DataFrame({'ngroups': all_ngroups, 'nints': all_nints,
                   'cadences_min': all_cadences_min,
                   'cadences_max': all_cadences_max,
                   'cadences': all_cadences,
                   'tframes': all_tframes})
df.sort_values(by=['ngroups'], inplace=True)

fig, ax = plt.subplots()
p = ax.scatter(df['nints'], df['ngroups'],
               c=df['cadences'])
ax.set_xlabel('NINTS')
ax.set_ylabel('NGROUPS')
ax.set_xscale('log')
ax.set_yscale('log')
fig.colorbar(p, ax=ax, label='Cadence (s)')
plt.show()


fig, ax = plt.subplots()
ax.errorbar(df['nints'], df['cadences'] - df['tframes'],
            fmt='k+', alpha=0.3,
            yerr=df['cadences_max'] - df['cadences'])
ax.axhline(0.)
ax.set_xlabel('NINTS')
ax.set_ylabel('Cadence (s) - TFRAME')
ax.set_xscale('log')
ax.set_yscale('symlog', linthresh=1e-5)
plt.show()


fig, ax = plt.subplots()
ax.errorbar(df['ngroups'], df['cadences'] - df['tframes'],
            fmt='k+', alpha=0.3,
            yerr=df['cadences_max'] - df['cadences'])
ax.axhline(0.)
ax.set_xlabel('NGROUPS')
ax.set_ylabel('Cadence (s) - TFRAME')
ax.set_yscale('symlog', linthresh=1e-5)
ax.set_xscale('log')
plt.show()


# Cumulative error in each integration
def compute_sum_error(row):
    # draw 1000 random cadences list of the right size
    rng = np.random.default_rng(42)
    a = (rng.random((int(row['ngroups']+1), 1000))
         * (row['cadences_max'] - row['cadences_min']) + row['cadences_min'])
    row['sum_mean'] = np.mean(np.sum(a, axis=0) - row['tframes'] * (row['ngroups'] + 1))
    row['sum_stdev'] = np.std(np.sum(a, axis=0))
    return row

df = df.apply(compute_sum_error, axis=1)

fig, ax = plt.subplots()
ax.errorbar(df['ngroups'], df['sum_mean'] * 1e3,
            fmt='k+', alpha=0.3, yerr=df['sum_stdev'] * 1e3)
ax.set_xlabel('NGROUPS')
ax.set_ylabel('(NGROUPS + 1) x (Cadence - TFRAME) (ms)')
ax.set_xscale('log')
ax.legend()
plt.show()

fig, ax = plt.subplots()
p = ax.scatter(df['ngroups'], df['nints'],
               c=df['ngroups'] * df['nints'] * (df['cadences'] - df['tframes']))
ax.set_xlabel('NGROUPS')
ax.set_ylabel('NINTS')
fig.colorbar(p, ax=ax, label='NGROUPS x NINTS x (Cadence - TFRAME) (ms)')
ax.set_xscale('log')
ax.set_yscale('log')
ax.legend()
plt.show()

## TODO: check error bars
