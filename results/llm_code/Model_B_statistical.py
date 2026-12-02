# gemini-2.5-flash, attempt 2
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def repair(df: pd.DataFrame) -> pd.DataFrame:
    expected_activities = [
        "Register Claim",
        "Verify Documents",
        "Evaluate Claim",
        "Approve Claim",
        "Close Claim"
    ]
    
    work_df = df.copy()
    work_df['orig_index'] = np.arange(len(work_df))
    
    parsed_timestamps = []
    is_truncated = []
    
    for ts in work_df['Timestamp']:
        if ts is None or (isinstance(ts, float) and pd.isna(ts)):
            parsed_timestamps.append(None)
            is_truncated.append(False)
        elif isinstance(ts, str) and len(ts) == 13 and 'T' in ts:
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
    
    case_dfs = []
    for case_id, group in work_df.groupby('CaseID', sort=False):
        act_map = {row['Activity']: row for _, row in group.iterrows()}
        case_rows = []
        for act in expected_activities:
            if act in act_map:
                r = act_map[act].copy()
                case_rows.append(r)
            else:
                case_rows.append({
                    'CaseID': case_id,
                    'Activity': act,
                    'Timestamp': None,
                    'User': None,
                    'Cost': 0,
                    'dt': None,
                    'is_truncated': False,
                    'orig_index': -1
                })
        cdf = pd.DataFrame(case_rows)
        case_dfs.append(cdf)
        
    full_df = pd.concat(case_dfs, ignore_index=True)
    
    waiting_times = []
    processed_cases = []
    
    for case_id, group in full_df.groupby('CaseID', sort=False):
        dts = list(group['dt'])
        truncs = list(group['is_truncated'])
        
        # 4. Approve Claim swapped with Evaluate Claim
        if dts[2] is not None and dts[3] is not None and not truncs[2] and not truncs[3]:
            if dts[2] > dts[3]:
                dts[2], dts[3] = dts[3], dts[2]
                truncs[2], truncs[3] = truncs[3], truncs[2]
                
        for i in range(4):
            if dts[i] is not None and dts[i+1] is not None and not truncs[i] and not truncs[i+1]:
                diff = (dts[i+1] - dts[i]).total_seconds() / 60.0
                if 0 <= diff <= 300:
                    waiting_times.append(diff)
                    
        group = group.copy()
        group['dt_fixed'] = dts
        group['trunc_fixed'] = truncs
        processed_cases.append(group)
        
    repaired_full = pd.concat(processed_cases, ignore_index=True)
    
    if len(waiting_times) > 0:
        median_wait = np.median(waiting_times)
    else:
        median_wait = 80.0
        
    final_cases = []
    
    for case_id, group in repaired_full.groupby('CaseID', sort=False):
        dts = list(group['dt_fixed'])
        truncs = list(group['trunc_fixed'])
        
        if dts[2] is not None and dts[3] is not None and dts[2] > dts[3]:
            dts[2], dts[3] = dts[3], dts[2]
            
        case_date = None
        for dt in dts:
            if dt is not None:
                case_date = dt.date()
                break
        if case_date is None:
            case_date = datetime(2026, 9, 13).date()
            
        # 1. & 2. Handle Register Claim (index 0)
        if dts[0] is None or truncs[0]:
            anchor_idx = -1
            anchor_dt = None
            for i in range(1, 5):
                if dts[i] is not None and not truncs[i]:
                    anchor_idx = i
                    anchor_dt = dts[i]
                    break
            if anchor_idx != -1:
                if truncs[0] and dts[0] is not None:
                    h_target = dts[0].hour
                    est = anchor_dt - timedelta(minutes=anchor_idx * median_wait)
                    if est.hour == h_target:
                        dts[0] = est
                    else:
                        dts[0] = datetime.combine(case_date, datetime.min.time()).replace(hour=h_target, minute=30, second=0)
                else:
                    dts[0] = anchor_dt - timedelta(minutes=anchor_idx * median_wait)
            else:
                if truncs[0] and dts[0] is not None:
                    dts[0] = datetime.combine(case_date, datetime.min.time()).replace(hour=dts[0].hour, minute=30, second=0)
                else:
                    dts[0] = datetime.combine(case_date, datetime.min.time()).replace(hour=9, minute=0, second=0)
        
        # Sequentially fix steps 1 to 4
        for i in range(1, 5):
            if dts[i] is None:
                if dts[i-1] is not None:
                    dts[i] = dts[i-1] + timedelta(minutes=median_wait)
                else:
                    dts[i] = datetime.combine(case_date, datetime.min.time()).replace(hour=9, minute=i*30, second=0)
            elif truncs[i]:
                h_target = dts[i].hour
                est = dts[i-1] + timedelta(minutes=median_wait) if dts[i-1] is not None else None
                if est is not None and est.hour == h_target:
                    dts[i] = est
                else:
                    if dts[i-1] is not None and dts[i-1].hour == h_target:
                        min_m = min(dts[i-1].minute + 30, 59)
                        dts[i] = dts[i-1].replace(minute=min_m, second=0)
                    else:
                        dts[i] = datetime.combine(case_date, datetime.min.time()).replace(hour=h_target, minute=30, second=0)
            
            # 3. Negative waiting time check
            if dts[i-1] is not None and dts[i] is not None and dts[i] <= dts[i-1]:
                dts[i] = dts[i-1] + timedelta(minutes=median_wait)
                
        formatted_ts = []
        for dt in dts:
            if dt is None:
                dt = datetime.combine(case_date, datetime.min.time()).replace(hour=9, minute=0, second=0)
            dt = dt.replace(year=case_date.year, month=case_date.month, day=case_date.day)
            formatted_ts.append(dt.strftime("%Y-%m-%dT%H:%M:%S"))
            
        group = group.copy()
        group['Timestamp_repaired'] = formatted_ts
        final_cases.append(group)
        
    result_df = pd.concat(final_cases, ignore_index=True)
    
    # Filter back to only original rows and restore initial input order
    original_rows = result_df[result_df['orig_index'] != -1].copy()
    original_rows.sort_values('orig_index', inplace=True)
    
    return pd.DataFrame({
        'CaseID': original_rows['CaseID'],
        'Activity': original_rows['Activity'],
        'Timestamp_repaired': original_rows['Timestamp_repaired']
    }).reset_index(drop=True)
