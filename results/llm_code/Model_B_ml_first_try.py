# gemini-2.5-flash, attempt 1
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def repair(df: pd.DataFrame) -> pd.DataFrame:
    # Make a working copy and ensure standard column types
    work = df.copy()
    work['Timestamp'] = work['Timestamp'].astype(str).replace(['None', 'nan', 'NAT'], None)
    
    # 1. Parse valid timestamps and format helper
    # Timestamps can be "YYYY-MM-DDTHH:MM:SS" or truncated "YYYY-MM-DDTHH"
    def parse_ts(val):
        if val is None or pd.isna(val):
            return None, None
        s = str(val)
        if len(s) == 13: # e.g. "2026-09-13T16"
            return s[:10], 'truncated'
        elif len(s) >= 19:
            return s[:19], 'full'
        return None, None

    parsed_dates = []
    ts_types = []
    for val in work['Timestamp']:
        d, t = parse_ts(val)
        parsed_dates.append(d)
        ts_types.append(t)
        
    work['_date_str'] = parsed_dates
    work['_ts_type'] = ts_types
    work['_dt'] = pd.to_datetime(work['Timestamp'], errors='coerce')

    # Expected activity sequence
    activity_order = [
        'Register Claim',
        'Verify Documents',
        'Evaluate Claim',
        'Approve Claim',
        'Close Claim'
    ]
    activity_to_idx = {act: i for i, act in enumerate(activity_order)}
    work['_act_idx'] = work['Activity'].map(activity_to_idx)

    # Sort within cases by file order (index order since input is in file order)
    work['_file_order'] = np.arange(len(work))

    # Identify and fix swapped Approve Claim / Evaluate Claim within each case
    # Error 4: Approve Claim timestamped before Evaluate Claim because values were swapped
    def fix_swaps(group):
        # group is sorted by _file_order
        acts = group['Activity'].tolist()
        dts = group['_dt'].tolist()
        
        # Check if Evaluate and Approve exist
        eval_idx = None
        app_idx = None
        for i, act in enumerate(acts):
            if act == 'Evaluate Claim':
                eval_idx = i
            elif act == 'Approve Claim':
                app_idx = i
                
        if eval_idx is not None and app_idx is not None:
            dt_eval = dts[eval_idx]
            dt_app = dts[app_idx]
            if dt_eval is not None and dt_app is not None and dt_app < dt_eval:
                # Swap their _dt, Timestamp, and original entries if both are full/valid timestamps
                # Actually, we can just swap the _dt values and the original Timestamp/parsed info
                orig_i = group.index[eval_idx]
                orig_j = group.index[app_idx]
                
                # Swap in work dataframe directly
                temp_dt = work.loc[orig_i, '_dt']
                work.loc[orig_i, '_dt'] = work.loc[orig_j, '_dt']
                work.loc[orig_j, '_dt'] = temp_dt
                
                temp_ts = work.loc[orig_i, 'Timestamp']
                work.loc[orig_i, 'Timestamp'] = work.loc[orig_j, 'Timestamp']
                work.loc[orig_j, 'Timestamp'] = temp_ts

                temp_type = work.loc[orig_i, '_ts_type']
                work.loc[orig_i, '_ts_type'] = work.loc[orig_j, '_ts_type']
                work.loc[orig_j, '_ts_type'] = temp_type

                temp_date = work.loc[orig_i, '_date_str']
                work.loc[orig_i, '_date_str'] = work.loc[orig_j, '_date_str']
                work.loc[orig_j, '_date_str'] = temp_date
                
        return group

    work.groupby('CaseID', group_keys=False).apply(fix_swaps)

    # Re-evaluate dt and date_str after potential swaps
    work['_dt'] = pd.to_datetime(work['Timestamp'], errors='coerce')
    work['_date_str'] = work['Timestamp'].apply(lambda x: str(x)[:10] if pd.notna(x) and len(str(x)) >= 10 else None)

    # Find the modal date per case to fill missing date parts for truncated/missing timestamps
    case_dates = work.groupby('CaseID')['_date_str'].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None)
    work['_case_date'] = work['CaseID'].map(case_dates)

    # Calculate waiting times and identify errors 1, 2, 3
    # We process case by case
    
    # Let's define features for ML training from correct intervals
    # Features: Activity, Previous Activity, User, Cost
    training_data = []
    
    # First pass: collect training data from strictly valid, chronologically consistent events (excluding Register Claim for waiting time)
    case_groups = list(work.groupby('CaseID', sort=False))
    
    for case_id, group in case_groups:
        group_sorted = group.sort_values('_file_order')
        prev_row = None
        for _, row in group_sorted.iterrows():
            curr_dt = row['_dt']
            curr_type = row['_ts_type']
            
            if prev_row is not None and prev_row['_dt'] is not None and curr_dt is not None:
                # Check if this interval is clean (full timestamps, non-negative)
                if curr_type == 'full' and prev_row['_ts_type'] == 'full' and curr_dt >= prev_row['_dt']:
                    wait_minutes = (curr_dt - prev_row['_dt']).total_seconds() / 60.0
                    # Training sample
                    training_data.append({
                        'Activity': row['Activity'],
                        'PrevActivity': prev_row['Activity'],
                        'User': row['User'],
                        'Cost': row['Cost'],
                        'WaitMinutes': wait_minutes
                    })
            prev_row = row

    train_df = pd.DataFrame(training_data)
    
    # Train ML model if we have training data, otherwise use median waiting time (~80 minutes)
    model = None
    if not train_df.empty:
        X = train_df[['Activity', 'PrevActivity', 'User', 'Cost']]
        y = train_df['WaitMinutes']
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), ['Activity', 'PrevActivity', 'User']),
                ('num', 'passthrough', ['Cost'])
            ]
        )
        model = Pipeline(steps=[('preprocessor', preprocessor),
                                ('regressor', RandomForestRegressor(n_estimators=50, random_state=42))])
        model.fit(X, y)

    # Second pass: Repair each case sequentially
    repaired_timestamps = []

    for case_id, group in case_groups:
        group_sorted = group.sort_values('_file_order')
        case_date = group_sorted['_case_date'].iloc[0]
        if pd.isna(case_date):
            case_date = "2026-01-01" # fallback
            
        case_dts = []
        prev_dt = None
        
        # We need to resolve timestamps in order. 
        # Since errors can include negative waiting times or missing/truncated values, 
        # let's reconstruct the sequence iteratively.
        
        rows_list = list(group_sorted.iterrows())
        
        # First, establish base datetimes for each event if possible, or flag as needing imputation
        resolved_dts = []
        for idx, row in rows_list:
            dt = row['_dt']
            ts_type = row['_ts_type']
            c_date = row['_case_date'] if pd.notna(row['_case_date']) else case_date
            
            if ts_type == 'full' and dt is not None:
                resolved_dts.append(dt)
            elif ts_type == 'truncated' and dt is not None:
                # Truncated has only hour, e.g. "2026-09-13T16" -> dt is parsed as 2026-09-13 16:00:00
                # We keep the hour and will adjust minute/second if needed, or place it correctly.
                resolved_dts.append(dt)
            else:
                resolved_dts.append(None)
                
        # Now enforce chronological order and fill missing/negative/invalid values
        # Register Claim is the start. If Register Claim is missing or invalid, estimate from next or set to case date 09:00:00
        if resolved_dts[0] is None:
            resolved_dts[0] = pd.to_datetime(case_date + "T09:00:00")
            
        prev_valid_dt = resolved_dts[0]
        
        for i in range(1, len(rows_list)):
            idx, row = rows_list[i]
            curr_dt = resolved_dts[i]
            ts_type = row['_ts_type']
            c_date = row['_case_date'] if pd.notna(row['_case_date']) else case_date
            
            # Predict waiting time using ML model
            pred_wait = 80.0 # default fallback
            if model is not None:
                prev_row = rows_list[i-1][1]
                X_pred = pd.DataFrame([{
                    'Activity': row['Activity'],
                    'PrevActivity': prev_row['Activity'],
                    'User': row['User'],
                    'Cost': row['Cost']
                }])
                pred_wait = model.predict(X_pred)[0]
                pred_wait = max(30.0, min(130.0, pred_wait)) # bound to expected 30-130 range
                
            expected_dt = prev_valid_dt + pd.Timedelta(minutes=pred_wait)
            
            is_faulty = False
            if curr_dt is None:
                is_faulty = True
            elif curr_dt < prev_valid_dt:
                # Error 3: negative waiting time
                is_faulty = True
            elif ts_type == 'truncated':
                # Error 2: truncated timestamp. Check if curr_dt falls within the specified hour and is after prev_valid_dt
                orig_str = str(row['Timestamp'])
                hour_prefix = orig_str # e.g. "2026-09-13T16"
                hour_start = pd.to_datetime(hour_prefix + ":00:00")
                hour_end = hour_start + pd.Timedelta(hours=1) - pd.Timedelta(seconds=1)
                
                if curr_dt < prev_valid_dt or not (hour_start <= curr_dt <= hour_end + pd.Timedelta(seconds=1)):
                    # Truncated timestamp is inconsistent or results in negative wait time.
                    # Place it within the hour, respecting expected waiting time if possible, or at hour_start / expected.
                    target_dt = hour_start + pd.Timedelta(minutes=30) # default inside hour
                    if expected_dt >= hour_start and expected_dt <= hour_end:
                        target_dt = expected_dt
                    elif expected_dt < hour_start:
                        target_dt = hour_start
                    else:
                        target_dt = hour_end
                    curr_dt = target_dt
                    is_faulty = False # repaired via truncation logic
                else:
                    # Valid truncated timestamp
                    pass
            
            if is_faulty:
                curr_dt = expected_dt
                
            # Ensure strictly non-decreasing order with previous
            if curr_dt < prev_valid_dt:
                curr_dt = prev_valid_dt + pd.Timedelta(minutes=1)
                
            resolved_dts[i] = curr_dt
            prev_valid_dt = curr_dt
            
        # Store back with original file order index
        for (idx, row), dt in zip(rows_list, resolved_dts):
            repaired_timestamps.append((idx, dt.strftime("%Y-%m-%dT%H:%M:%S")))

    # Sort repaired timestamps back to original DataFrame index order
    repaired_timestamps.sort(key=lambda x: x[0])
    repaired_ts_series = [ts for idx, ts in repaired_timestamps]

    result_df = pd.DataFrame({
        'CaseID': work['CaseID'],
        'Activity': work['Activity'],
        'Timestamp_repaired': repaired_ts_series
    })

    return result_df
