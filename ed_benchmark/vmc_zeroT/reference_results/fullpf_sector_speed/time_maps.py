"""Time the complete sector planner and fingerprint every actual projector."""
import hashlib
import time
import numpy as np
from run_unrestricted_vmc import geometry
import fullpf_sector_search as search
from unittest.mock import patch

def main():
    original = search.projectors
    for l1, l2 in [(2,1), (1,2), (2,2)]:
        cfg = dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,filling='11/36',nf=None)
        g, nf = geometry(cfg)
        matrices = []
        def capture(*args):
            s = original(*args)
            matrices.append(s)
            return s
        for repeat in range(2):
            matrices.clear()
            with patch.object(search,'projectors',capture):
                start, w = time.process_time(), time.perf_counter()
                rows = search.enumerate_sectors(g)
                cpu, wall = time.process_time()-start, time.perf_counter()-w
            assert len(matrices)==len(rows)
            h = hashlib.sha256()
            for s, row in zip(matrices, rows):
                h.update(str((row['id'],row['momentum'],s.point)).encode())
                for a in (s.forward,s.inverse,s.coeff):
                    h.update(a.tobytes())
            print(l1,l2,len(rows),repeat,round(cpu,6),round(wall,6),h.hexdigest(),flush=True)
if __name__=='__main__':
    main()
