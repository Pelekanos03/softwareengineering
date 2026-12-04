# gemini-2.5-flash, attempt 1
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def repair(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure correct initial types
    df = df.copy()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Cost'] = pd.to_numeric(df['Cost'], errors='coerce')

    # Define standard process order
    standard_order = [
        'Register Claim',
        'Verify Documents',
        'Evaluate Claim',
        'Approve Claim',
        'Close Claim'
    ]
    order_map = {act: i for i, act in enumerate(standard_order)}

    # Step 1: Fix swapped Approve Claim and Evaluate Claim per case
    repaired_rows = []
    for case_id, g in df.groupby('CaseID', sort=False):
        g = g.copy().reset_index(drop=True)
        # Check if Evaluate and Approve are both present and swapped
        eval_idx = g.index[g['Activity'] == 'Evaluate Claim']
        app_idx = g.index[g['Activity'] == 'Approve Claim']
        if len(eval_idx) > 0 and len(app_idx) > 0:
            e_idx = eval_idx[0]
            a_idx = app_idx[0]
            t_eval = g.loc[e_idx, 'Timestamp']
            t_app = g.loc[a_idx, 'Timestamp']
            if pd.notna(t_eval) and pd.notna(t_app) and t_app < t_eval:
                # Swap their timestamps
                g.loc[e_idx, 'Timestamp'], g.loc[a_idx, 'Timestamp'] = t_app, t_eval
        repaired_rows.append(g)
    
    df_step1 = pd.concat(repaired_rows, ignore_index=True)

    # Step 2: Compute waiting times and identify correct vs faulty events
    # We first extract date (day) per case from any available timestamp
    case_dates = {}
    for case_id, g in df_step1.groupby('CaseID', sort=False):
        valid_ts = g['Timestamp'].dropna()
        if len(valid_ts) > 0:
            case_dates[case_id] = valid_ts.iloc[0].normalize()
        else:
            case_dates[case_id] = pd.Timestamp('2026-01-01')

    # Assign expected position and previous activity
    df_step1['Expected_Pos'] = df_step1['Activity'].map(order_map)
    
    # Compute waiting times relative to previous event in the case
    records = []
    for case_id, g in df_step1.groupby('CaseID', sort=False):
        g = g.reset_index(drop=True)
        prev_act = 'None'
        prev_ts = pd.NaT
        for idx, row in g.iterrows():
            current_ts = row['Timestamp']
            is_truncated = False
            
            # Check if original string was truncated (only hour)
            # We can check the original input df at same position
            orig_val = df.loc[row.name, 'Timestamp']
            if isinstance(orig_val, str) and len(orig_val.strip()) == 13: # e.g. "2026-09-13T16"
                is_truncated = True

            # Determine if timestamp is missing or NaT
            is_missing = pd.isna(current_ts)

            # Check negative waiting time against previous valid timestamp
            is_negative = False
            if not is_missing and not is_truncated and pd.notna(prev_ts) and current_ts < prev_ts:
                is_negative = True

            # Mark as faulty
            faulty = is_missing or is_truncated or is_negative

            records.append({
                'Original_Index': row.name,
                'CaseID': case_id,
                'Activity': row['Activity'],
                'User': row['User'],
                'Cost': row['Cost'],
                'Timestamp': current_ts,
                'Prev_Activity': prev_act,
                'Is_Faulty': faulty,
                'Is_Missing': is_missing,
                'Is_Truncated': is_truncated,
                'Is_Negative': is_negative
            })

            if not is_missing and not is_truncated and not is_negative:
                prev_ts = current_ts
            # If current is truncated or negative or missing, we don't advance prev_ts cleanly unless estimated later
            prev_act = row['Activity']

    work_df = pd.DataFrame(records)

    # Step 3: Train Machine Learning model on correct events to predict waiting time (minutes)
    # Calculate waiting times for correct events
    train_rows = []
    for case_id, g in work_df.groupby('CaseID', sort=False):
        g = g.reset_index(drop=True)
        last_valid_ts = None
        for idx, row in g.iterrows():
            if not row['Is_Faulty'] and pd.notna(row['Timestamp']):
                if last_valid_ts is not None:
                    wait_mins = (row['Timestamp'] - last_valid_ts).total_seconds() / 60.0
                    if 0 <= wait_mins <= 500: # reasonable bounds for training
                        train_rows.append({
                            'Activity': row['Activity'],
                            'Prev_Activity': row['Prev_Activity'],
                            'User': str(row['User']),
                            'Cost': row['Cost'] if pd.notna(row['Cost']) else 0,
                            'Wait_Mins': wait_mins
                        })
                last_valid_ts = row['Timestamp']

    train_data = pd.DataFrame(train_rows)
    
    # Fallback median if training data is too small
    default_median_wait = 60.0
    if len(train_data) > 10:
        X_train = train_data[['Activity', 'Prev_Activity', 'User', 'Cost']]
        y_train = train_data['Wait_Mins']

        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), ['Activity', 'Prev_Activity', 'User']),
                ('num', 'passthrough', ['Cost'])
            ]
        )
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(n_estimators=50, random_state=42))
        ])
        model.fit(X_train, y_train)
    else:
        model = None
        if len(train_data) > 0:
            default_median_wait = train_data['Wait_Mins'].median()

    # Step 4: Repair timestamps sequentially per case
    final_timestamps = {}

    for case_id, g in work_df.groupby('CaseID', sort=False):
        g = g.reset_index(drop=True)
        base_date = case_dates[case_id]
        
        # Pass 1: establish firm timestamps where possible, or estimate
        case_ts = []
        last_good_ts = None
        
        for idx, row in g.iterrows():
            ts = row['Timestamp']
            is_faulty = row['Is_Faulty']
            
            if not is_faulty and pd.notna(ts):
                last_good_ts = ts
                case_ts.append(ts)
            else:
                # Need estimation
                # Predict wait time using model if available
                wait_pred = default_median_wait
                if model is not None:
                    pred_df = pd.DataFrame([{
                        'Activity': row['Activity'],
                        'Prev_Activity': row['Prev_Activity'],
                        'User': str(row['User']),
                        'Cost': row['Cost'] if pd.notna(row['Cost']) else 0
                    }])
                    try:
                        wait_pred = model.predict(pred_df)[0]
                        wait_pred = max(5.0, min(wait_pred, 300.0)) # bounding
                    except Exception:
                        pass
                
                if row['Is_Truncated']:
                    # Truncated timestamp: "YYYY-MM-DDTHH"
                    orig_str = str(df.loc[row['Original_Index'], 'Timestamp'])
                    hour_part = int(orig_str.split('T')[1])
                    hour_start = base_date + pd.Timedelta(hours=hour_part)
                    # Place it within that hour, but after last_good_ts if applicable
                    est_ts = hour_start + pd.Timedelta(minutes=30)
                    if last_good_ts is not None and est_ts < last_good_ts:
                        est_ts = last_good_ts + pd.Timedelta(minutes=1)
                    last_good_ts = est_ts
                    case_ts.append(est_ts)
                elif row['Is_Negative'] or row['Is_Missing']:
                    if last_good_ts is not None:
                        est_ts = last_good_ts + pd.Timedelta(minutes=wait_pred)
                    else:
                        # First event missing
                        est_ts = base_date + pd.Timedelta(hours=8) # Default start hour 8 AM
                    last_good_ts = est_ts
                    case_ts.append(est_ts)
                else:
                    # Should not reach here, but fallback
                    if last_good_ts is not None:
                        est_ts = last_good_ts + pd.Timedelta(minutes=30)
                    else:
                        est_ts = base_date + pd.Timedelta(hours=9)
                    last_good_ts = est_ts
                    case_ts.append(est_ts)

        # Ensure monotonicity strictly within the case
        for i in range(1, len(case_ts)):
            if case_ts[i] <= case_ts[i-1]:
                case_ts[i] = case_ts[i-1] + pd.Timedelta(minutes=1)

        for idx, val in zip(g['Original_Index'], case_ts):
            final_timestamps[idx] = val

    # Assemble output DataFrame
    output_df = df.copy()
    output_df['Timestamp_repaired'] = pd.Series(final_timestamps).sort_index()
    
    # Format to required ISO string format "YYYY-MM-DDTHH:MM:SS"
    output_df['Timestamp_repaired'] = output_df['Timestamp_repaired'].dt.strftime('%Y-%m-%dT%H:%M:%S')

    return output_df[['CaseID', 'Activity', 'Timestamp_repaired']]
