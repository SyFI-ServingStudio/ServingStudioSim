"""Unswapped M=128,N=128 SM100/SM103 attention. Only the validated specialization is included."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re,struct

def fl(x):return '0f'+struct.pack('>f',x).hex()
@dataclass(frozen=True)
class Cfg:
    rows:int;heads:int;pages:int;width:int
    bn:int=128;stages:int=4;singleton:int=1;fast:int=5791;emu:int=16;smem:int=182272

@lru_cache(2)
def _template(short):return (Path(__file__).parent/('short.ptx.in' if short else 'full.ptx.in')).read_text()

def use_chunk(c):
    # 128 selected pages cover 2048 tokens. Rows outside the observed append
    # geometry are still valid because the bound checks actual per-slot validity.
    return c.pages > 128 and c.rows+2048 >= c.pages*16

@lru_cache(1)
def _chunk():
    return (Path(__file__).parent/'chunk.ptx.in').read_text()

def generate(c):
    assert c.rows>=1 and c.heads in (16,128) and c.pages>=1 and 1<=c.width<=128
    n=2*((c.width+15)//16);b=32768+4*34816+5248
    params=dict(HALFSTAT=180224,ROWS=c.rows,LASTROW=c.rows-1,WIDTH=c.width,PAGES=c.pages,H=c.heads,VECN=c.heads*24,
                NT=n,NHALF=n//2,NEXIT=n+2,LASTBAR=b+4*8+((n-1)%4)*8,LASTPHASE=((n-1)//4)&1)
    return re.sub(r'@([A-Z]+)@',lambda m:str(params[m[1]]),_chunk() if use_chunk(c) else _template(c.pages<=128))
