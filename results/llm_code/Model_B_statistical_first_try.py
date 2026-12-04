# gemini-2.5-flash, attempt 1
import pandas as pd
import numpy as np

def repair(df: pd.DataFrame) -> pd.DataFrame:
    # Expected activity order
    expected_order = [
        "Register Claim",
        "Verify Documents",
        "Evaluate Claim",
        "Approve Claim",
        "Close Claim"
    ]
    activity_to_idx = {act: i for i, act in enumerate(expected_order)}
    
    # Copy df to avoid modifying original
    work_df = df.copy()
    
    # Parse timestamps as datetime
    work_df["dt"] = pd.to_datetime(work_df["Timestamp"], errors="coerce")
    
    # We will process each case individually
    repaired_timestamps = []
    
    # First pass: collect valid waiting times to compute median wait per transition
    transition_waits = {i: [] for i in range(len(expected_order) - 1)}
    
    # Helper to check if a list of datetimes is strictly increasing
    def is_strictly_increasing(dts):
        for i in range(len(dts) - 1):
            if pd.isna(dts[i]) or pd.isna(dts[i+1]) or dts[i] >= dts[i+1]:
                return False
        return True

    case_data = []
    for case_id, g in work_df.groupby("CaseID", sort=False):
        # Align activities to the expected order of 5 steps
        # If there are missing or duplicate activities, map them by position or expected order
        sub_rows = []
        # Create a mapping from expected activity to its event row in g
        act_to_row = {}
        for _, row in g.iterrows():
            act = row["Activity"]
            if act in activity_to_idx:
                # If multiple, take the first or latest? Usually one per step.
                if act not in act_to_row:
                    act_to_row[act] = row
        
        # Build the 5-step sequence for this case
        case_dts = []
        case_rows = []
        for act in expected_order:
            if act in act_to_row:
                row = act_to_row[act]
                case_dts.append(row["dt"])
                case_rows.append(row)
            else:
                # Missing activity placeholder
                case_rows.append(None)
                case_dts.append(pd.NaT)
                
        case_data.append((case_id, case_rows, case_dts))
        
        # Check for clean transitions to gather statistics
        # Need to handle swapped Evaluate/Approve if they are the only issue
        dts_list = case_dts.copy()
        # Fix swap if Evaluate and Approve are swapped
        if not pd.isna(dts_list[2]) and not pd.isna(dts_list[3]) and dts_list[2] > dts_list[3]:
            dts_list[2], dts_list[3] = dts_list[3], dts_list[2]
            
        # Check if strictly increasing and no truncated/missing
        valid = True
        for dt in dts_list:
            if pd.isna(dt):
                valid = False
                break
        if valid:
            # check if original had hourly truncation (e.g., minute/second are 0 and original string was length 13)
            # Actually, let's just check if they are strictly increasing after swap
            if dts_list[0] <= dts_list[1] <= dts_list[2] <= dts_list[3] <= dts_list[4]:
                for i in range(4):
                    wait = (dts_list[i+1] - dts_list[i]).total_seconds() / 60.0
                    if 30 <= wait <= 130:
                        transition_waits[i].appnd = transition_waits[i].append(wait)
                        
    # Compute median wait times
    median_waits = {}
    for i in range(4):
        waits = transition_waits[i]
        if waits:
            median_waits[i] = np.median(waits)
        else:
            median_waits[i] = 60.0 # Default fallback within 30-130 range
            
    # Second pass: repair each case
    # Re-collect per original row order to match input df
    output_records = []
    
    for case_id, case_rows, case_dts in case_data:
        # 1. Check for swap between Evaluate Claim (idx 2) and Approve Claim (idx 3)
        dt2 = case_dts[2]
        dt3 = case_dts[3]
        
        # Identify if timestamps are hourly truncated (string format check on original input)
        # We can inspect the original Timestamp string from case_rows
        is_truncated = [False]*5
        for i, row in enumerate(case_rows):
            if row is not None and row["Timestamp"] is not None:
                ts_str = str(row["Timestamp"])
                if len(ts_str) == 13 and "T" in ts_str: # e.g. "2026-09-13T16"
                    is_truncated[i] = True

        # Handle swap: if Evaluate Claim > Approve Claim and both present
        swapped = False
        if not pd.isna(dt2) and not pd.isna(dt3) and dt2 > dt3:
            # Check if swapping them resolves or improves order
            case_dts[2], case_dts[3] = dt3, dt2
            dt2, dt3 = case_dts[2], case_dts[3]
            swapped = True

        # Handle truncated timestamps: restrict to that hour if needed, or estimate
        # If truncated, dt has minutes=0, seconds=0. We should ensure it's within the hour and consistent.
        # Actually, truncated means only the hour is given, e.g., "2026-09-13T16". pandas parsed this as 16:00:00.
        # If it's truncated, we treat it as a base point and adjust if it violates waiting times, 
        # but keep it within the same hour if possible.
        
        # Reconstruct / adjust sequence iteratively
        # Let's build a clean list of datetimes dts
        dts = case_dts.copy()
        
        # Fix missing or negative waiting times / violations
        # Forward pass to enforce minimum order and reasonable gaps
        for i in range(1, 5):
            prev_dt = dts[i-1]
            curr_dt = dts[i]
            expected_wait = median_waits[i-1] * 60 # in seconds
            
            # If current is missing, or before previous, or waiting time is way off/negative
            if pd.isna(curr_dt) or (not pd.isna(prev_dt) and curr_dt < prev_dt):
                if not pd.isna(prev_dt):
                    dts[i] = prev_dt + pd.Timedelta(seconds=expected_wait)
                else:
                    pass # will handle backwards if needed
            else:
                # Check waiting time from previous
                if not pd.isna(prev_dt):
                    wait = (curr_dt - prev_dt).total_seconds()
                    # If negative or excessively large/small and current was truncated or estimated, we can nudge it?
                    # The prompt says: "leave every correct timestamp exactly as it is."
                    # Only repair faults: 
                    # 1. missing timestamp (None)
                    # 2. truncated timestamp (only hour) -> wait, if it's truncated, is it already correct or does it need exact minutes? 
                    # "truncated timestamp with only the hour... (true value is inside that hour)"
                    # This implies truncated timestamps MUST be adjusted to have proper minutes/seconds inside that hour, 
                    # consistent with waiting times!
                    if is_truncated[i]:
                        # Must be within the same hour as curr_dt
                        target = prev_dt + pd.Timedelta(seconds=expected_wait) if not pd.isna(prev_dt) else curr_dt
                        # Ensure target is in the same hour as curr_dt (which has minutes=0, seconds=0)
                        hour_start = curr_dt.replace(minute=0, second=0, microsecond=0)
                        hour_end = hour_start + pd.Timedelta(hours=1) - pd.Timedelta(seconds=1)
                        if hour_start <= target <= hour_end:
                            dts[i] = target
                        else:
                            # If expected target is outside the hour, clamp to the hour while keeping order
                            if target < hour_start:
                                dts[i] = hour_start
                            elif target > hour_end:
                                dts[i] = hour_end
                            else:
                                dts[i] = target

        # Backward pass to fix any remaining backward issues (e.g. if Register Claim was missing or needed adjustment)
        for i in range(3, -1, -1):
            curr_dt = dts[i]
            next_dt = dts[i+1]
            expected_wait = median_waits[i] * 60
            if not pd.isna(next_dt) and (pd.isna(curr_dt) or curr_dt > next_dt):
                dts[i] = next_dt - pd.Timedelta(seconds=expected_wait)

        # Final check for any remaining NaTs or invalid order
        # Ensure strict monotonicity
        for i in range(1, 5):
            if pd.isna(dts[i]) or (not pd.isna(dts[i-1]) and dts[i] <= dts[i-1]):
                if not pd.isna(dts[i-1]):
                    dts[i] = dts[i-1] + pd.Timedelta(minutes=60)
                else:
                    dts[i] = pd.Timestamp("2026-01-01 00:00:00") # Extreme fallback

        # Map back to the original rows of this case in their original order
        # Note: g contains the exact rows in their original file order for this case
        for _, row in g.iterrows():
            act = row["Activity"]
            if act in activity_to_idx:
                idx = activity_to_idx[act]
                final_dt = dts[idx]
            else:
                final_dt = row["dt"] if not pd.isna(row["dt"]) else pd.Timestamp("2026-01-01 00:00:00")
            
            output_records.append({
                "CaseID": row["CaseID"],
                "Activity": row["Activity"],
                "Timestamp_repaired": final_dt,
                "_orig_index": row.name
            })

    out_df = pd.DataFrame(output_records)
    # Sort back to original input order using stored original index
    out_df = out_df.sort_values("_orig_index").drop(columns=["_orig_index"])
    
    # Format Timestamp_repaired as ISO string "YYYY-MM-DDTHH:MM:SS"
    out_df["Timestamp_repaired"] = out_df["Timestamp_repaired"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    
    # Select exact output columns requested
    return out_df[["CaseID", "Activity", "Timestamp_repaired"]]
