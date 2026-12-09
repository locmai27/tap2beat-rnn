"""Record eight beats of spacebar taps in a Unix terminal, after a four-beat count-in."""

import argparse
import select
import sys
import termios
import time
import tty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpm", type=int, default=120)
    args = parser.parse_args()
    if not 30 <= args.bpm <= 300:
        parser.error("BPM must be between 30 and 300")
    if not sys.stdin.isatty():
        parser.error("Run this recorder in an interactive terminal")
    period = 60 / args.bpm
    print("Four-beat count-in, then tap SPACE for eight beats. Ctrl-C cancels.")
    for beat in range(4):
        print(f"Count-in {beat + 1}\a", flush=True)
        time.sleep(period)
    tokens = [0] * 32
    original = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        start = time.monotonic()
        next_beat = 0
        while (elapsed := time.monotonic() - start) < 8 * period:
            if elapsed >= next_beat * period:
                print(f"Beat {next_beat + 1}\a", flush=True)
                next_beat += 1
            if select.select([sys.stdin], [], [], 0.005)[0]:
                if sys.stdin.read(1) == " ":
                    step = int((time.monotonic() - start) / period * 4 + 0.5)
                    if step < 32:
                        tokens[step] = 1
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, original)
    print("Pattern:", "".join(map(str, tokens)))


if __name__ == "__main__":
    main()
