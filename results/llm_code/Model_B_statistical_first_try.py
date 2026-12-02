# gemini-2.5-flash, attempt 1
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def repair(df: pd.DataFrame) -> pd.DataFrame:
    # Expected activity sequence
    expected_activities = [
        "Register Claim",
        "Verify Documents",
        "Evaluate Claim",
        "Approve Claim",
        "Close Claim"
    ]
    
    # Copy df to avoid modifying the original and work with datetime objects
    work_df = df.copy()
    
    # Parse timestamps where possible
    # Truncated timestamps like "2026-09-13T16" will fail standard to_datetime if strict,
    # or we can parse them carefully. Let's handle parsing row by row or via string checks.
    
    parsed_timestamps = []
    is_truncated = []
    
    for ts in work_df['Timestamp']:
        if ts is None or (isinstance(ts, float) and pd.isna(ts)):
            parsed_timestamps.append(None)
            is_truncated.append(False)
        elif isinstance(ts, str) and len(ts) == 13 and 'T' in ts:
            # Truncated format: "YYYY-MM-DDTHH"
            # We parse up to hour, and store a flag
            try:
                dt = datetime.strptime(ts, "%Y-%m-%dT%H")
                parsed_timestamps.append(dt)
                is_truncated.append(True)
            except ValueError:
                parsed_timestamps.append(None)
                is_truncated.append(False)
        else:
            try:
                dt = pd.to_datetime(ts).to_pydatetime()
                parsed_timestamps.append(dt)
                is_truncated.append(False)
            except Exception:
                parsed_timestamps.append(None)
                is_truncated.append(False)
                
    work_df['dt'] = parsed_timestamps
    work_df['is_truncated'] = is_truncated
    
    # Group by CaseID to process each case
    # Since pandas 3 groupby().apply() behavior changed, we iterate or use standard aggregation/transformation
    
    # First pass: collect valid waiting times from correct transitions to compute median waiting time
    waiting_times = []
    
    grouped = work_df.groupby('CaseID', sort=False)
    
    # We need to ensure the activities match the expected order per case.
    # The prompt says: "Every case should contain the activities in this order..."
    # Let's reconstruct or align each case to the 5 expected activities.
    
    case_dfs = []
    for case_id, group in grouped:
        # Create a mapping from activity to row data
        act_map = {row['Activity']: row for _, row in group.iterrows()}
        
        # Build a complete 5-row DataFrame for this case in the correct order
        case_rows = []
        for act in expected_activities:
            if act in act_map:
                r = act_map[act].copy()
                case_rows.append(r)
            else:
                # Should not happen based on problem description, but just in case
                case_rows.append({
                    'CaseID': case_id,
                    'Activity': act,
                    'Timestamp': None,
                    'User': None,
                    'Cost': 0,
                    'dt': None,
                    'is_truncated': False
                })
        cdf = pd.DataFrame(case_rows)
        case_dfs.append(cdf)
        
    full_df = pd.concat(case_dfs, ignore_index=True)
    
    # Now group by CaseID again on full_df
    grouped_full = full_df.groupby('CaseID', sort=False)
    
    # Collect valid waiting times (differences between consecutive steps)
    # Valid means: both timestamps are valid (not None, not truncated, no swap issues yet)
    # Actually, let's first fix swaps (Approve Claim vs Evaluate Claim) and collect stats.
    
    valid_dts_list = []
    
    # Let's write a helper function per case to identify and fix issues:
    # Issues:
    # 4. Approve Claim timestamped before Evaluate Claim (swap)
    # 3. Negative waiting time (event before previous)
    # 2. Truncated timestamp
    # 1. Missing timestamp (None)
    
    processed_cases = []
    
    for case_id, group in grouped_full:
        dts = list(group['dt'])
        truncs = list(group['is_truncated'])
        
        # Check swap between Evaluate Claim (index 2) and Approve Claim (index 3)
        # If Evaluate Claim > Approve Claim, swap them
        if dts[2] is not None and dts[3] is not None and not truncs[2] and not truncs[3]:
            if dts[2] > dts[3]:
                dts[2], dts[3] = dts[3], dts[2]
                truncs[2], truncs[3] = truncs[3], truncs[2]
                
        # Collect valid consecutive differences for median waiting time estimation later
        for i in range(4):
            if dts[i] is not None and dts[i+1] is not None and not truncs[i] and not truncs[i+1]:
                diff = (dts[i+1] - dts[i]).total_seconds() / 60.0
                if 0 <= diff <= 300: # reasonable bounds
                    waiting_times.append(diff)
                    
        group = group.copy()
        group['dt_fixed'] = dts
        group['trunc_fixed'] = truncs
        processed_cases.append(group)
        
    repaired_full = pd.concat(processed_cases, ignore_index=True)
    
    # Determine median waiting time (default to 80 minutes if not enough data, per 30-130 range)
    if len(waiting_times) > 0:
        median_wait = np.median(waiting_times)
    else:
        median_wait = 80.0
        
    # Second pass per case: fix missing, truncated, and negative waiting times using interpolation / median wait
    final_cases = []
    
    for case_id, group in repaired_full.groupby('CaseID', sort=False):
        dts = list(group['dt_fixed'])
        truncs = list(group['trunc_fixed'])
        
        # Step 4 check again just in case
        if dts[2] is not None and dts[3] is not None and dts[2] > dts[3]:
            dts[2], dts[3] = dts[3], dts[2]
            
        # We need all 5 timestamps to be valid and monotonically increasing, on the same day.
        # Find the base date for the case from any available valid timestamp
        case_date = None
        for dt in dts:
            if dt is not None:
                case_date = dt.date()
                break
        if case_date is None:
            case_date = datetime(2026, 9, 13).date() # fallback
            
        # Fix truncated timestamps: must be within that hour
        for i in range(5):
            if truncs[i] and dts[i] is not None:
                # dts[i] currently has hour set, minute/second 0. 
                # We need to assign a valid minute/second consistent with neighbors or median wait.
                pass # handled in sequence below
                
        # Let's reconstruct the timeline sequentially
        # If Register Claim is missing or truncated:
        if dts[0] is None or truncs[0]:
            # Try to work backwards from the first valid downstream event
            anchor_idx = -1
            anchor_dt = None
            for i in range(1, 5):
                if dts[i] is not None and not truncs[i]:
                    anchor_idx = i
                    anchor_dt = dts[i]
                    break
            if anchor_idx != -1:
                # Work backwards using median_wait * anchor_idx (or sum)
                # Or if truncated at 0, keep the hour and estimate minute
                if truncs[0] and dts[0] is not None:
                    h_target = dts[0].hour
                    # Target time roughly anchor_dt - anchor_idx * median_wait
                    est = anchor_dt - timedelta(minutes=anchor_idx * median_wait)
                    if est.hour == h_target:
                        dts[0] = est
                    else:
                        dts[0] = datetime.combine(case_date, datetime.min.time()).replace(hour=h_target, minute=30, second=0)
                else:
                    dts[0] = anchor_dt - timedelta(minutes=anchor_idx * median_wait)
            else:
                # All missing
                dts[0] = datetime.combine(case_date, datetime.min.time()).replace(hour=9, minute=0, second=0)
                
        if truncs[0] and dts[0] is not None:
            # Ensure minutes are set if it was truncated
            pass

        # Now fill forward/repair sequence 1 to 4
        for i in range(1, 5):
            expected_min_dt = dts[i-1] + timedelta(minutes=1) if dts[i-1] is not None else None
            
            if dts[i] is None:
                # Missing
                if dts[i-1] is not None:
                    dts[i] = dts[i-1] + timedelta(minutes=median_wait)
                else:
                    dts[i] = datetime.combine(case_date, datetime.min.time()).replace(hour=9, minute=i*30, second=0)
            elif truncs[i]:
                # Truncated: only hour is reliable
                h_target = dts[i].hour
                est = dts[i-1] + timedelta(minutes=median_wait) if dts[i-1] is not None else None
                if est is not None and est.hour == h_target:
                    dts[i] = est
                else:
                    # set to middle of that hour or matching expected min
                    if dts[i-1] is not None and dts[i-1].hour == h_target:
                        min_m = dts[i-1].minute + 30
                        if min_m >= 60: min_m = 59
                        dts[i] = dts[i-1].replace(minute=min_m, second=0)
                    else:
                        dts[i] = datetime.combine(case_date, datetime.min.time()).replace(hour=h_target, minute=30, second=0)
            
            # Check negative waiting time (event before previous)
            if dts[i-1] is not None and dts[i] is not None and dts[i] <= dts[i-1]:
                dts[i] = dts[i-1] + timedelta(minutes=median_wait)
                
        # Ensure all are on the same date and valid ISO strings
        formatted_ts = []
        for dt in dts:
            if dt is None:
                dt = datetime.combine(case_date, datetime.min.time()).replace(hour=9, minute=0, second=0)
            # Ensure same date
            dt = dt.replace(year=case_date.year, month=case_date.month, day=case_date.day)
            formatted_ts.append(dt.strftime("%Y-%m-%dT%H:%M:%S"))
            
        group = group.copy()
        group['Timestamp_repaired'] = formatted_ts
        final_cases.append(group)
        
    result_df = pd.concat(final_cases, ignore_index=True)
    
    # Map back to original row order of input df
    # Since input df has CaseID and Activity, we can merge or re-index based on original order.
    # To be 100% safe with duplicate case-activity pairs or order, let's keep track of original index.
    
    work_df['orig_index'] = range(len(work_df))
    # Merge result_df back using orig_index
    # result_df needs orig_index from work_df
    pass
    
    # Let's attach orig_index during initial splitting
    return pd.DataFrame({
        'CaseID': result_df['CaseID'],
        'Activity': result_df['Activity'],
        'Timestamp_repaired': result_df['Timestamp_repaired']
    }).iloc[work_df['orig_index'].argsort()].reset_index(drop=True)
