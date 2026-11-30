from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd


def build(root, out, seed, first, last, per_bin=100):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / p).exists() for p in ('images.npy', 'metadata.parquet', 'summary.json')):
        raise FileExistsError(f'Output already exists: {out}. Choose a new --out directory.')
    n_per_month = 5 * per_bin
    expected = (last-first+1)*12*n_per_month
    img = np.lib.format.open_memmap(out/'images.npy', mode='w+', dtype=np.uint8,
                                    shape=(expected,64,60))
    rows, audit, pos = [], [], 0
    for year in range(first, last+1):
        prefix = f'20d_month_has_vb_[20]_ma_{year}'
        label_path = root/f'{prefix}_labels_w_delay.feather'
        image_path = root/f'{prefix}_images.dat'
        df = pd.read_feather(label_path)
        required = ['Date','StockID','MarketCap','Ret_5d','Ret_20d','Ret_60d','Ret_month','EWMA_vol']
        if not set(required).issubset(df.columns):
            raise ValueError(f'Missing columns in {label_path}')
        if image_path.stat().st_size != len(df)*64*60:
            raise ValueError(f'Image/label count mismatch in {year}')
        raw = np.memmap(image_path, mode='r', dtype=np.uint8, shape=(len(df),64,60))
        df['source_row'] = np.arange(len(df),dtype=np.int64)
        df['Date'] = pd.to_datetime(df['Date'],errors='raise')
        if df['Date'].isna().any() or df['StockID'].isna().any():
            raise ValueError(f'Missing identifiers in {year}')
        df['StockID'] = df['StockID'].astype(str)
        if df.duplicated(['Date','StockID']).any():
            raise ValueError(f'Duplicate Date/StockID in {year}')
        dates = df['Date'].drop_duplicates().sort_values()
        if len(dates)!=12 or set(dates.dt.month)!=set(range(1,13)) or not dates.dt.year.eq(year).all():
            raise ValueError(f'Expected 12 monthly dates in {year}')
        df['cap_abs'] = pd.to_numeric(df['MarketCap'], errors='coerce').abs()
        for date,g in df.groupby('Date',sort=True):
            # Signed CRSP-derived cap is retained; abs is our explicit size convention.
            eligible = g[np.isfinite(g['cap_abs']) & (g['cap_abs']>0)].copy()
            eligible = eligible.sort_values(['cap_abs','StockID'],kind='stable')
            if len(eligible)<n_per_month:
                raise ValueError(f'Too few eligible stocks at {date}')
            selected = []
            for q, idx in enumerate(np.array_split(np.arange(len(eligible)),5),1):
                part = eligible.iloc[idx]
                # Stable per-month/stratum RNG, independent of labels or other months.
                rng = np.random.default_rng(np.random.SeedSequence([seed,int(date.strftime('%Y%m%d')),q]))
                take = rng.choice(len(part),size=per_bin,replace=False)
                block = part.iloc[np.sort(take)].copy()
                block['size_quintile'] = q
                selected.append(block)
                audit.append(dict(Date=date, size_quintile=q, eligible=len(part), selected=len(block),
                                  raw_negative_cap=int((block.MarketCap<0).sum()),
                                  cap_min=float(part.cap_abs.min()),cap_max=float(part.cap_abs.max()),
                                  missing_R20=int((~np.isfinite(block.Ret_20d)).sum()),
                                  missing_month=int((~np.isfinite(block.Ret_month)).sum())))
            sel = pd.concat(selected,ignore_index=True)
            sel['source_year'] = year
            sel['image_index'] = np.arange(pos,pos+len(sel),dtype=np.int64)
            sel['period'] = 'development' if year<=2000 else 'test'
            # Conservative boundary: exclude December 2000 from supervised development.
            sel['boundary_excluded'] = bool(year==2000 and date.month==12)
            sel['valid_R20'] = np.isfinite(sel['Ret_20d']) & (sel['Ret_20d']>=-1)
            sel['valid_month'] = np.isfinite(sel['Ret_month']) & (sel['Ret_month']>=-1)
            sel['label_R20'] = (sel['Ret_20d']>0).astype('Int8').where(sel['valid_R20'])
            pixels = raw[sel['source_row'].to_numpy()]
            if not np.isin(pixels,[0,255]).all():
                raise ValueError(f'Unexpected pixel values at {date}')
            img[pos:pos+len(sel)] = pixels
            rows.append(sel)
            pos += len(sel)
        print(f'[OK] {year} raw={len(df):,} selected={12*n_per_month:,} total={pos:,}',flush=True)
        del raw
    assert pos == expected
    img.flush()
    del img
    meta=pd.concat(rows,ignore_index=True)
    assert meta.image_index.tolist()==list(range(expected))
    assert not meta.duplicated(['Date','StockID']).any()
    assert meta.groupby(['Date','size_quintile']).size().eq(per_bin).all()
    meta.to_parquet(out/'metadata.parquet',index=False)
    pd.DataFrame(audit).to_csv(out/'monthly_audit.csv',index=False)
    # Visual alignment spot check using official source index mapping.
    for year in sorted(meta.source_year.unique()):
        m=meta[meta.source_year==year].iloc[0]
        p=root/f'20d_month_has_vb_[20]_ma_{year}_images.dat'
        original=np.memmap(p,mode='r',dtype=np.uint8).reshape(-1,64,60)
        saved=np.load(out/'images.npy',mmap_mode='r')
        assert np.array_equal(saved[int(m.image_index)],original[int(m.source_row)])
        del original,saved
    dev=meta.period.eq('development') & ~meta.boundary_excluded & meta.valid_R20
    test=meta.period.eq('test')
    summary=dict(seed=seed,first_year=first,last_year=last,stocks_per_month=n_per_month,
                 n_images=len(meta),n_dates=int(meta.Date.nunique()),n_unique_stocks=int(meta.StockID.nunique()),
                 development_rows=int(meta.period.eq('development').sum()),development_valid_R20=int(dev.sum()),
                 test_rows=int(test.sum()),test_valid_R20=int((test & meta.valid_R20).sum()),
                 test_valid_month=int((test & meta.valid_month).sum()),
                 negative_cap_selected=int((meta.MarketCap<0).sum()),
                 invalid_R20=int((~meta.valid_R20).sum()),invalid_month=int((~meta.valid_month).sum()),
                 metadata_sha256=hashlib.sha256((out/'metadata.parquet').read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print(f'[SAVED] {out}')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/raw/monthly_20d'))
    p.add_argument('--out',type=Path,default=Path('data/processed/jkx_stratified500'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--first',type=int,default=1993)
    p.add_argument('--last',type=int,default=2019)
    a=p.parse_args(); build(a.root,a.out,a.seed,a.first,a.last)
