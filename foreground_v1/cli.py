"""The same solo-length-v1 file, socket and input transports as length.sh."""
import argparse
from pathlib import Path
import socket

from note_length_v1 import cli as transport
from readyline.features import FAMILIES
from .runtime import POLICIES, create


def make(sr, args):
    return create(sr, args.policy, args.role)


def main():
    parser = argparse.ArgumentParser(description='BS2 Foreground v1: one performed MIDI line, including releases.')
    sub = parser.add_subparsers(dest='cmd', required=True)
    file = sub.add_parser('file', help='ensemble audio to unquantized MIDI')
    file.add_argument('input')
    file.add_argument('-o', '--output', required=True)
    file.add_argument('--events')
    file.add_argument('--notes')
    replay = sub.add_parser('replay', help='pace a recording into the software receiver')
    replay.add_argument('input')
    live = sub.add_parser('live', help='capture mono audio and send note pairs')
    live.add_argument('--device')
    live.add_argument('--rate', type=int, default=48000)
    live.add_argument('--seconds', type=float)
    live.add_argument('--capture-checksum')
    receive = sub.add_parser('receive', help='verify a software session')
    receive.add_argument('--log')
    for p in (replay,live,receive):
        p.add_argument('--socket',default=str(Path(__file__).with_name('foreground.sock')))
    for p in (file,replay,live):
        p.add_argument('--policy', choices=tuple(POLICIES), default='balanced',
                       help='balanced (default), clean (fewer extras), open (more pickups)')
        p.add_argument('--role','--soloist', choices=FAMILIES+('piano',), default='auto',
                       help='auto for full songs; a fixed family for the whole input; piano preserves original v1')
        p.add_argument('--block',type=int,default=480)
    a = parser.parse_args()
    if a.cmd == 'receive':
        return transport.receive(a)
    if not 1 <= a.block <= 65536:
        parser.error('invalid block size')
    if a.cmd == 'live':
        if a.seconds is not None and a.seconds <= 0:
            parser.error('seconds must be positive')
        if a.device and a.device.isdigit():
            a.device = int(a.device)
    # Only in this standalone CLI process. The installed v1 transport looks up
    # its stream factory at call time. Do not patch it on package import.
    old = transport.make
    try:
        transport.make = make
        if a.cmd == 'file':
            return transport.file(a)
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
            sock.connect(str(Path(a.socket).resolve()))
            sock.settimeout(3)
            return (transport.live if a.cmd=='live' else transport.replay)(a,sock)
    finally:
        transport.make = old


if __name__ == '__main__':
    main()
