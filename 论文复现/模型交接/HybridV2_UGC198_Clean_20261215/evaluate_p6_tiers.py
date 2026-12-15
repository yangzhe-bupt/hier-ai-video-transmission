"""P6 policy used by both UGC198 training and dev diagnostics."""
import math
from functools import lru_cache
import team6_transport as p
import runtime as h
run=h

@lru_cache(maxsize=None)
def covers_three(k,m):
    # Worst number of protected symbols in ANY run of 3 consecutive datagrams.
    ids=p.order(m,k)
    return max(sum(ix<p.K+m for ix in ids[j:j+3]) for j in range(len(ids)-2))<=m

class Protected(p.Controller):
    """Do not depend on knowing future losses. Add a floor using the actual layout."""
    def __init__(self,*args):
        super().__init__(*args)
        self.last_sent=0

    def choose(self,prepared):
        floor=3 if not self.window else 1
        if self.failed or any(any(r) for r in self.window):
            floor=max(floor,2)
        if self.m:  # Feedback timeout. Keep at least the most recent protection.
            floor=max(floor,min(4,self.last_sent+1))
        pending=self.m
        try:
            while floor<=4:
                self.m=floor
                k,m=super().choose(prepared)
                if covers_three(k,m):
                    self.last_sent=m
                    return k,m
                floor=m+1
        finally:
            self.m=pending
        raise ValueError("No feasible protected layout")
def video_bytes(cap):
    return math.floor((cap-p.AUDIO)*1000/48)-p.IP-p.FEEDBACK.size
