"""Compare the engine's UCI move lists with Stockfish's (perft 1) on random games.

  cuda/build/test_chess --uci-dump > dump.txt
  python tools/uci_check.py dump.txt [stockfish]
"""
import subprocess
import sys

sf = subprocess.Popen([sys.argv[2] if len(sys.argv) > 2 else "/usr/games/stockfish"], stdin=subprocess.PIPE,
                      stdout=subprocess.PIPE, text=True, bufsize=1)
bad = n = 0
special = {"castle": 0, "promo": 0, "ep": 0}
for line in open(sys.argv[1]):
    if "|" not in line:  # test_chess prints its self-checks first
        continue
    hist, ours = line.rstrip("\n").split("|")
    ours = set(ours.split())
    sf.stdin.write(f"position startpos moves {hist}\ngo perft 1\n")
    sf.stdin.flush()
    theirs = set()
    while True:
        l = sf.stdout.readline()
        if l.startswith("Nodes searched"):
            break
        if ":" in l and not l.startswith("info"):
            theirs.add(l.split(":")[0].strip())
    n += 1
    special["castle"] += sum(m in ("e1g1", "e1c1", "e8g8", "e8c8") for m in ours)
    special["promo"] += sum(len(m) == 5 for m in ours)
    if ours != theirs:
        bad += 1
        if bad <= 5:
            print("MISMATCH after", hist or "(start)", "ours-only", sorted(ours - theirs), "sf-only", sorted(theirs - ours))
sf.stdin.write("quit\n")
sf.stdin.flush()
print(f"{n} positions, {bad} mismatches; castling-like moves {special['castle']}, promotions {special['promo']}")
print("UCI CHECK OK" if bad == 0 else "UCI CHECK FAILED")
