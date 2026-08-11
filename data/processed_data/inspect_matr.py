import pickle, pathlib, sys
p=pathlib.Path('MATR_b1c39.pkl')
print('exists', p.exists())
# import optional modules
try:
    import pandas as pd
except Exception as e:
    pd=None
    print('pandas import failed:', e)
try:
    import numpy as np
except Exception as e:
    np=None
    print('numpy import failed:', e)
try:
    import torch
except Exception:
    torch=None

obj=None
if pd is not None:
    try:
        obj=pd.read_pickle(p)
        print('Loaded with pandas.read_pickle ->',type(obj))
    except Exception as e:
        print('pandas.read_pickle failed:', e)

if obj is None:
    try:
        with open(p,'rb') as f:
            obj=pickle.load(f)
        print('Loaded with pickle.load ->', type(obj))
    except Exception as e:
        print('pickle.load failed:', e)

print('\nTop-level type:', type(obj))

if isinstance(obj, dict):
    print('\nKeys:', list(obj.keys()))
    for k,v in obj.items():
        print('\nKey',k,'type',type(v))
        if isinstance(v, (list,tuple)):
            print(' len=',len(v))
            if len(v)>0:
                print(' sample type',type(v[0]))
                if isinstance(v[0], dict):
                    print(' sample keys', list(v[0].keys())[:20])
        elif pd is not None and isinstance(v,pd.DataFrame):
            df=v
            print(' DataFrame shape', df.shape)
        elif hasattr(v,'shape'):
            print(' shape', getattr(v,'shape'))
        else:
            print(' sample repr', repr(v)[:200])

# look for cycle_data-like entries
cycle_key=None
if isinstance(obj, dict):
    for k in obj.keys():
        if 'cycle' in k.lower() or 'data' in k.lower():
            cycle_key=k
            break
if cycle_key:
    cd=obj[cycle_key]
    print('\nUsing', cycle_key, 'of type', type(cd))
    if pd is not None:
        try:
            if isinstance(cd,pd.DataFrame):
                df=cd
            else:
                df=pd.DataFrame(cd)
            print('DataFrame shape', df.shape)
            print('Columns:', list(df.columns))
            print('\nDtypes:\n', df.dtypes)
            print('\nHead:\n', df.head(5).to_string())
            print('\nDescribe numeric:\n', df.select_dtypes(include=['number']).describe().to_string())
            print('\nMissing per column:\n', df.isna().sum().to_string())
        except Exception as e:
            print('Could not coerce to DataFrame:', e)
else:
    print('No cycle-like key found')
