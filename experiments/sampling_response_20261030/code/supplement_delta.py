"""Approved single1/255 dose export; does not modify the old8/255 implementation."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
from finite_delta import finite_pair
def write_pair(folder,anchor_png,gradient):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    with Image.open(anchor_png) as im:a=np.array(im.convert('RGB'),dtype=np.float64)/255
    values=finite_pair(a,gradient,target=1/255,maximum=4/255)
    for name,row in values.items():
        array=row.pop('array');p=folder/(name+'.png');Image.fromarray(array).save(p)
        row.update(png=str(p),png_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return values
