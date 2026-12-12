import fcntl,time
from snapshot import ROOT
def heavy():
    (ROOT/'build').mkdir(exist_ok=True)
    fd=(ROOT/'build/ready2-separator.lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX)
    for _ in range(120):
        if int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable:')).split()[1])//1024>=1800:return fd
        time.sleep(1)
    raise RuntimeError('insufficient RAM for optional separator; resume later')
