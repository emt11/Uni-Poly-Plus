"""Fetch the three content-pinned CPython 3.11 wheels into private Data/ only."""
from pathlib import Path
import json
import hashlib
import urllib.request
import sys
import zipfile

from scripts.chainmap_common import CACHE, sha256, write, require, iso, OUT, headroom

WHEELS={'tblite':('0.8.0','43d440860feb904154373d9862d5e4187b773e38a1ff273af55d047f0cef14ef'),
        'cffi':('2.0.0','8941aaadaf67246224cee8c3803777eed332a19d909b47e29c9842ef1e79ac26'),
        'pycparser':('2.23','e5c6e8d3fbad53479cab09ac03729e0a9faf2bee3db8208a550daf5af81a5934')}


def setup():
    import time
    import os
    require(sys.version_info[:2]==(3,11) and CACHE.resolve()==CACHE and os.environ['CUDA_VISIBLE_DEVICES']=='',
            'wrong environment')
    files=CACHE/'wheels'
    files.mkdir(exist_ok=True)
    vendor=CACHE/'vendor'
    require(not vendor.exists(),'dependency destination occupied')
    rec={}
    for name,(version,identity) in WHEELS.items():
        while not headroom():
            time.sleep(2)
        url=f'https://pypi.org/pypi/{name}/{version}/json'
        with urllib.request.urlopen(url,timeout=15) as response:
            urls=json.load(response)['urls']
        row,=[item for item in urls if item['digests']['sha256']==identity]
        path=files/row['filename']
        require(path.parent==files and path.suffix=='.whl' and row['url'].startswith('https://files.pythonhosted.org/'),'source')
        if not path.exists():
            with urllib.request.urlopen(row['url'],timeout=20) as stream:
                buf=stream.read()
            require(hashlib.sha256(buf).hexdigest()==identity,'wheel hash')
            with path.open('xb') as f:
                f.write(buf)
        require(sha256(path)==identity,'wheel mismatched')
        rec[name]=dict(version=version,source=row['url'],sha256=identity,path=path.name)
    vendor.mkdir()
    for item in rec.values():
        with zipfile.ZipFile(files/item['path']) as bundle:
            for entry in bundle.namelist():
                require((vendor/entry).resolve().is_relative_to(vendor) and '.data/' not in entry,'nonlocal wheel layout')
            bundle.extractall(vendor)
    write(OUT/'dependencies.json',dict(utc=iso(),root=str(vendor),packages=rec,files={
        str(p.relative_to(vendor)):sha256(p) for p in vendor.rglob('*') if p.is_file()}))


if __name__=='__main__':
    setup()
