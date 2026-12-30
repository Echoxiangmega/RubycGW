"""No second writer for same branch; separate seeds remain independent."""
import tempfile
from vmc_run_lock import writer_lock

def test_lock():
    with tempfile.TemporaryDirectory() as root:
        with writer_lock(root,'lc_opposite'):
            with writer_lock(root,'ps_co_even'):pass
            try:
                with writer_lock(root,'lc_opposite'):raise AssertionError('writer escaped lock')
            except RuntimeError as e:assert 'already running' in str(e)
        with writer_lock(root,'lc_opposite'):pass
        print('Concurrent writer rejected and different seeds remain independent',flush=True)
if __name__=='__main__':test_lock()
