"""Route E variant of the crossrow kernel (routes/e_ring/gen.py: sepi_peel + nanosleep in correction spins, on routes/d_softmax msa2_fa4_softmax)."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re,struct

def fl(x):return '0f'+struct.pack('>f',x).hex()
@dataclass(frozen=True)
class Cfg:
    rows:int;heads:int;pages:int;width:int
    bn:int=128;stages:int=4;singleton:int=1;fast:int=5791;emu:int=16;smem:int=231424

SMS=148
def grid_of(c):return max(1,min(c.rows,1*SMS))

def use_chunk(c):
    return c.pages <= 128 or c.rows+2048 >= c.pages*16

@lru_cache(1)
def _template():return (Path(__file__).parent/'cross.ptx.in').read_text()
ROWMAP='mov.u32 c_rbase,bi; mov.u32 c_rstride,%nctaid.x; setp.ge.u32 pred,bi,@ROWS@; sub.u32 xx,@ROWS@,bi; add.u32 xx,xx,c_rstride; sub.u32 xx,xx,1; div.u32 c_nrows,xx,c_rstride; @pred mov.u32 c_nrows,0;'

def generate(c):
    assert c.rows>=1 and c.heads in (16,128) and c.pages>=1 and 1<=c.width<=128
    n=2*((c.width+15)//16)
    params=dict(VECN=c.heads*24,ROWS=c.rows,LASTROW=c.rows-1,WIDTH=c.width,PAGES=c.pages,H=c.heads,NT=n,FIXNT='' if use_chunk(c) else f'mov.u32 xx,{n};',HALFSTAT=180224)
    s=_template().replace('@ROWMAP@',ROWMAP)
    return re.sub(r'@([A-Z]+)@',lambda m:str(params[m[1]]),s)
