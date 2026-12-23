"""Print the network path and selection-file name select157.py uses for (lr tag, training steps, sampling steps)."""
import sys
from select157 import net_path, sel_path
tag, k, st = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
print(net_path(tag, k, 1), sel_path(tag, k, st))
