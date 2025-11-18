# data_pipeline.py
import pandas as pd
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import numpy as np # Needed for DST check


import pandas as pd
import numpy as np

def is_europe_dst(dt_index: pd.DatetimeIndex) -> pd.Series:
    """
    Determines if Europe/London is likely observing DST for given timestamps,
    assuming the input index represents UTC time, even if timezone-naive.

    Uses fixed date rules (last Sunday of March to last Sunday of October).

    Args:
        dt_index: A pandas DatetimeIndex (timezone-naive, assumed UTC equivalent).

    Returns:
        A pandas Series (aligned with dt_index) of integers (1 if DST, 0 if not).
    """
    if not isinstance(dt_index, pd.DatetimeIndex):
        raise TypeError("Input must be a pandas DatetimeIndex.")

    # --- Ensure index is naive for internal calculations ---
    # (This should ideally already be done before calling, but double-check)
    if dt_index.tz is not None:
        # print("Warning in is_europe_dst: Received timezone-aware index. Converting to naive for calculation.")
        dt_index = dt_index.tz_localize(None) # Make naive copy for calculations

    # Create a Series with the index to map results back
    is_dst_series = pd.Series(0, index=dt_index) # Default to 0

    unique_years = dt_index.year.unique()

    for year in unique_years:
        try:
            # --- Calculate DST Start/End Dates as NAIVE Timestamps ---
            # Calculate dates first
            march_31 = pd.Timestamp(f'{year}-03-31')
            days_to_subtract_start = (march_31.dayofweek + 1) % 7
            dst_start_date = march_31 - pd.Timedelta(days=days_to_subtract_start)
            # DST starts at 1 AM (assuming UTC context)
            dst_start_dt_naive = dst_start_date + pd.Timedelta(hours=1) # Naive Timestamp

            oct_31 = pd.Timestamp(f'{year}-10-31')
            days_to_subtract_end = (oct_31.dayofweek + 1) % 7
            dst_end_date = oct_31 - pd.Timedelta(days=days_to_subtract_end)
            # DST ends at 1 AM (assuming UTC context)
            dst_end_dt_naive = dst_end_date + pd.Timedelta(hours=1) # Naive Timestamp

            # --- Apply to the Series for the current year using NAIVE comparison ---
            year_mask = (dt_index.year == year)
            # Compare the naive index directly with the naive DST boundary timestamps
            in_dst_period_mask = (dt_index >= dst_start_dt_naive) & (dt_index < dst_end_dt_naive)

            is_dst_series.loc[year_mask & in_dst_period_mask] = 1

        except Exception as e:
            # Capture error during date calculation/comparison for a specific year
            print(f"Warning: Could not calculate DST for year {year}: {e}")
            # Keep default 0 for this year if calculation fails

    return is_dst_series.astype(int)
import pandas as pd
import numpy as np

def load_data(filepath='hist_db_1h.csv'):
    """
    Enhanced data loading pipeline with comprehensive validation and reporting.
    Automatically applies fixes, including ffill after resampling.
    Returns cleaned DataFrame with consistent hourly frequency.
    """
    print(f"=== Loading {filepath} ===\n")

    # --- Load raw data ---
    try:
        df = pd.read_csv(
            filepath,
            parse_dates=['ts'],
            dtype={
                'o': 'float64', 'h': 'float64', 'l': 'float64',
                'c': 'float64', 'volCcy': 'float64'
            }
        ).sort_values('ts')
        print(f"Initial rows: {len(df):,}")
    except Exception as e:
        raise ValueError(f"Load failed: {str(e)}")

    # --- Initialize issues tracker ---
    issues = {}
    original_df_shape = df.shape # For logging changes

    # 1. Timestamp Validation
    ts_checks = {
        'Null timestamps': df['ts'].isna(),
        'Duplicate timestamps': df.duplicated(subset=['ts'], keep=False),
    }
    
    for name, mask in ts_checks.items():
        if mask.any():
            issues[f"TIMESTAMP: {name}"] = {
                'count': mask.sum(),
                'sample': df[mask].head(3).to_dict('records')
            }

    # --- Set index before most data checks for consistency ---
    if 'ts' in df.columns:
        df = df.set_index('ts').sort_index()
    else:
        issues["CRITICAL: 'ts' column missing after load"] = {
            'count': len(df),
            'sample_string': "The 'ts' column for timestamps was not found or not parsed correctly."
        }
        # Early exit or handle gracefully if 'ts' is missing. For now, report and continue.

    # 2. Temporal Integrity (Hourly)
    missing_timestamps_details = {} # To store details for logging fixes
    if isinstance(df.index, pd.DatetimeIndex) and not df.empty:
        expected_range = pd.date_range(df.index.min(), df.index.max(), freq='h')
        missing = expected_range.difference(df.index)
        missing_timestamps_details['count'] = len(missing) # Store count for fix log
        
        if len(missing) > 0:
            sample_size = min(5, len(missing))
            sample_missing_list = missing[:sample_size].tolist()
            if len(missing) > sample_size:
                sample_missing_list.append("...")
                sample_missing_list.extend(missing[-sample_size:].tolist())
            
            gaps_series = pd.Series(missing).diff().dropna()
            longest_gap_timedelta = gaps_series.max() if not gaps_series.empty else None
            
            issues["TEMPORAL: Missing hours"] = {
                'count': len(missing),
                'sample_timestamps': sample_missing_list,
                'date_range': {'first_missing': missing[0], 'last_missing': missing[-1]},
                'longest_gap_duration_hours': longest_gap_timedelta.total_seconds()/3600 if pd.notna(longest_gap_timedelta) else None
            }
    else:
        issues["TEMPORAL: Integrity check skipped"] = {
            'count': 0,
            'sample_string': "Skipped due to non-DatetimeIndex or empty DataFrame."
        }

    # 3. Data Quality Checks
    cols_to_check_all_nans = ['o', 'h', 'l', 'c', 'volCcy']
    for col in cols_to_check_all_nans:
        if col in df.columns:
            if df[col].isna().all():
                issues[f"DATA: Column '{col}' is ENTIRELY NaN"] = {
                    'count': len(df),
                    'sample_string': f"The entire column '{col}' consists of NaN values."
                }
        else:
            issues[f"DATA: Column '{col}' is MISSING"] = {
                'count': len(df),
                'sample_string': f"The expected data column '{col}' was not found."
            }

    data_integrity_checks = {
        'Sporadic Null OHLC values': df[['o','h','l','c']].isna().any(axis=1) if all(c in df.columns for c in ['o','h','l','c']) else pd.Series(False, index=df.index),
        'Negative volume values': (df['volCcy'] < 0) if 'volCcy' in df.columns else pd.Series(False, index=df.index),
        'High < Low values': (df['h'] < df['l']) if all(c in df.columns for c in ['h','l']) else pd.Series(False, index=df.index),
        'Close outside HL range': ((df['c'] > df['h']) | (df['c'] < df['l'])) if all(c in df.columns for c in ['c','h','l']) else pd.Series(False, index=df.index),
        'Identical consecutive OHLC rows': (df[['o','h','l','c']].diff().fillna(1).eq(0).all(axis=1)) if all(c in df.columns for c in ['o','h','l','c']) else pd.Series(False, index=df.index)
    }

    for name, mask in data_integrity_checks.items():
        if mask.any():
            affected_periods = []
            if isinstance(df.index, pd.DatetimeIndex) and not df.empty :
                 affected_periods = [
                    str(group.index[0].date())
                    for _, group in df[mask].groupby(pd.Grouper(freq='D'))
                    if not group.empty
                ][:5]
            issues[f"DATA INTEGRITY: {name}"] = {
                'count': mask.sum(),
                'sample': df[mask].head(3).to_dict('records'),
                'periods': affected_periods
            }

    # --- Display Issues ---
    if issues:
        print("\n=== FOUND ISSUES (prior to automated fixes) ===")
        for category, details in issues.items():
            print(f"\n🔴 {category}: {details['count']} cases")
            if 'sample_string' in details: print(f"  Details: {details['sample_string']}")
            elif 'sample' in details and isinstance(details['sample'], list):
                print("  Sample cases:")
                for row_dict in details['sample']:
                    formatted_sample = {k: (f"{v:.2f}" if isinstance(v, float) else v) for k,v in row_dict.items()}
                    print(f"    {formatted_sample}")
            if 'periods' in details and details['periods']: print(f"  Affected dates (sample): {', '.join(details['periods'])}")
            if 'sample_timestamps' in details and details['sample_timestamps']:
                print("  Missing timestamps sample:"); [print(f"    {ts_sample}") for ts_sample in details['sample_timestamps']]
            if 'longest_gap_duration_hours' in details and pd.notna(details['longest_gap_duration_hours']):
                print(f"  Longest gap duration: {details['longest_gap_duration_hours']:.1f}h")
    else:
        print("✅ No data quality issues found in initial scan.")

    # --- DEFINE FIX ACTIONS (based on identified issues) ---
    fix_actions = {
        'drop_duplicates': "TIMESTAMP: Duplicate timestamps" in issues,
        'resample_hourly_and_ffill': "TEMPORAL: Missing hours" in issues,
        'fix_ohlc_bounds': any(k for k in issues if "High < Low" in k or "Close outside HL" in k),
        'clean_volume': any(k for k in issues if "Negative volume" in k or ("Sporadic Null OHLC" in k and 'volCcy' in df.columns and df['volCcy'].isna().any()))
    }
    
    # Guard fix actions based on column existence/integrity
    if not (all(c in df.columns for c in ['h','l','c']) and 
            not issues.get(f"DATA: Column 'h' is ENTIRELY NaN") and
            not issues.get(f"DATA: Column 'l' is ENTIRELY NaN") and
            not issues.get(f"DATA: Column 'c' is ENTIRELY NaN")):
        if fix_actions['fix_ohlc_bounds']:
             print("INFO: `fix_ohlc_bounds` will be skipped due to missing/all-NaN OHLC columns.")
        fix_actions['fix_ohlc_bounds'] = False

    if not ('volCcy' in df.columns and not issues.get(f"DATA: Column 'volCcy' is ENTIRELY NaN")):
        if fix_actions['clean_volume']:
            print("INFO: `clean_volume` will be skipped due to missing/all-NaN volCcy column.")
        fix_actions['clean_volume'] = False

    df_fixed = df.copy() # Work on a copy for fixes

    # --- APPLYING AUTOMATED FIXES ---
    print("\n=== APPLYING AUTOMATED FIXES ===")
    if not any(fix_actions.values()):
        print("No applicable automated fixes identified or enabled.")
    
    if fix_actions['drop_duplicates'] and isinstance(df_fixed.index, pd.DatetimeIndex):
        num_dupes_before = df_fixed.index.duplicated().sum()
        if num_dupes_before > 0:
            df_fixed = df_fixed[~df_fixed.index.duplicated(keep='first')]
            print(f"ACTION: Removed {num_dupes_before} duplicate timestamps (kept first entry).")

    if fix_actions['resample_hourly_and_ffill'] and isinstance(df_fixed.index, pd.DatetimeIndex) and not df_fixed.empty:
        original_len = len(df_fixed)
        num_missing_timestamps = missing_timestamps_details.get('count', 0) # Get count from earlier check

        full_hourly_range = pd.date_range(start=df_fixed.index.min(), end=df_fixed.index.max(), freq='h')
        df_fixed = df_fixed.reindex(full_hourly_range)
        print(f"ACTION: Resampled/Reindexed to {len(df_fixed)} hourly intervals (was {original_len}).")
        
        if num_missing_timestamps > 0: # If there were gaps that reindex filled with NaNs
            # Count NaNs before ffill for logging, specifically for OHLCV columns
            nans_before_ffill = df_fixed[cols_to_check_all_nans].isna().sum().sum()
            df_fixed.ffill(inplace=True)
            nans_after_ffill = df_fixed[cols_to_check_all_nans].isna().sum().sum()
            print(f"ACTION: Forward-filled NaNs after resampling. ({nans_before_ffill - nans_after_ffill} NaNs potentially filled by ffill).")
            # Note: ffill won't fill NaNs at the very beginning of the DataFrame if they exist.
            # Consider a bfill for those if necessary, or ensure first rows are good.
            if df_fixed[cols_to_check_all_nans].iloc[0].isna().any():
                print("WARNING: First row(s) may still contain NaNs after ffill if data started with NaNs or a long gap.")
                # Optionally, bfill the very start:
                # df_fixed.bfill(inplace=True)
                # print("ACTION: Attempted bfill for any remaining NaNs at the start.")
    
    if fix_actions['fix_ohlc_bounds']:
        if all(c in df_fixed.columns for c in ['h','l','c']): # Double check cols exist
            hl_swap_mask = df_fixed['h'] < df_fixed['l']
            if hl_swap_mask.any():
                df_fixed.loc[hl_swap_mask, ['h','l']] = df_fixed.loc[hl_swap_mask, ['l','h']].values
                print(f"ACTION: Fixed {hl_swap_mask.sum()} High < Low inconsistencies by swapping.")
            
            # Clip 'c' ensuring 'l' and 'h' are not NaN for the row being clipped
            # This can be slow if done row by row. Pandas clip handles NaNs gracefully (NaN remains NaN).
            valid_lh_for_clip = df_fixed['l'].notna() & df_fixed['h'].notna()
            df_fixed.loc[valid_lh_for_clip, 'c'] = df_fixed.loc[valid_lh_for_clip, 'c'].clip(
                lower=df_fixed.loc[valid_lh_for_clip, 'l'], 
                upper=df_fixed.loc[valid_lh_for_clip, 'h']
            )
            print(f"ACTION: Close prices clipped to be within High-Low range (where L/H are not NaN).")

    if fix_actions['clean_volume']:
        if 'volCcy' in df_fixed.columns: # Double check col exists
            neg_vol_count = (df_fixed['volCcy'] < 0).sum()
            nan_vol_count_before_fix = df_fixed['volCcy'].isna().sum()

            df_fixed['volCcy'] = df_fixed['volCcy'].clip(lower=0) # Fix negatives
            df_fixed['volCcy'] = df_fixed['volCcy'].fillna(0)     # Fill NaNs
            
            if neg_vol_count > 0: print(f"ACTION: Clipped {neg_vol_count} negative volume entries to 0.")
            # nan_vol_count_before_fix might include those filled by ffill already if resample happened
            # This step ensures any *remaining* NaNs in volCcy are 0.
            # More accurate log:
            nan_vol_filled_this_step = nan_vol_count_before_fix - df_fixed['volCcy'].isna().sum()
            if nan_vol_filled_this_step > 0 :
                 print(f"ACTION: Filled {nan_vol_filled_this_step} NaN volume entries with 0 in clean_volume step.")
            elif nan_vol_count_before_fix > 0 and nan_vol_filled_this_step == 0:
                 print(f"INFO: NaN volume entries were already handled (e.g., by ffill or none existed before this step). Ensured volCcy is 0 for any new NaNs.")


    # --- Final Validation on df_fixed ---
    print("\n=== FINAL STATUS (after automated fixes) ===")
    print(f"DataFrame shape post-fixes: {df_fixed.shape} (Original: {original_df_shape})")
    if isinstance(df_fixed.index, pd.DatetimeIndex) and not df_fixed.empty:
        print(f"Date range: {df_fixed.index.min()} to {df_fixed.index.max()}")
    else:
        print(f"Date range: N/A (index not datetime or empty DataFrame)")
    
    total_nans_fixed = df_fixed.isna().sum()
    if total_nans_fixed.sum() > 0:
        print(f"Null values REMAINING per column after fixes:\n{total_nans_fixed[total_nans_fixed > 0]}")
    else:
        print("No null values remaining after fixes.")
    print(f"Total null values remaining after fixes: {total_nans_fixed.sum()}")
    
    final_cols_to_return = [col for col in ['o','h','l','c','volCcy'] if col in df_fixed.columns]
    if not final_cols_to_return:
        print("WARNING: No standard OHLCV columns found in the final DataFrame.")
        return df_fixed # Return whatever is left
        
    return df_fixed[final_cols_to_return]