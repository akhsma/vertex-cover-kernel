"""Exact minimum vertex cover sizes for a batch of undirected graphs.

A minimum vertex cover is the complement of a maximum independent set, and
a maximum independent set is a maximum clique in the complement graph.
Each graph is solved exactly with a bitmask branch-and-bound maximum-clique
search (Tomita-style greedy colouring bound) on the complement: isolated
vertices are counted into the independent set up front, the remaining
vertices are ordered by ascending degree so the colouring bound bites
early, and two greedy independent sets seed the incumbent.  All adjacency
is held in Python integers, so neighbourhood intersections are single
machine-level big-int operations even at the 40-vertex limit.

Reads the batch from the single file in /input and writes one answer per
line to the matching file in /output, as graded.  With no /input batch it
reads standard input and writes standard output, which is how the public
sample is checked.
"""

import os
import sys


def cover_size(n, adj):
    """Exact minimum vertex cover size of the graph given by bitmask rows."""
    verts = [i for i in range(n) if adj[i]]
    isolated = n - len(verts)
    if not verts:
        return 0
    verts.sort(key=lambda i: adj[i].bit_count())
    pos = [-1] * n
    for i, v in enumerate(verts):
        pos[v] = i
    m = len(verts)
    full = (1 << m) - 1
    comp = [0] * m   # complement adjacency: the graph cliques are sought in
    nadj = [0] * m   # original adjacency, relabelled
    for i, v in enumerate(verts):
        a = 0
        rest = adj[v]
        while rest:
            lsb = rest & -rest
            a |= 1 << pos[lsb.bit_length() - 1]
            rest ^= lsb
        nadj[i] = a
        comp[i] = full & ~a & ~(1 << i)

    # Incumbent 1: greedy independent set, always taking a lowest-degree
    # vertex of what remains.
    best = 0
    rest = full
    while rest:
        v = -1
        bd = 99
        mm = rest
        while mm:
            lsb = mm & -mm
            x = lsb.bit_length() - 1
            d = (nadj[x] & rest).bit_count()
            if d < bd:
                bd = d
                v = x
            mm ^= lsb
        best += 1
        rest &= ~(nadj[v] | (1 << v))
    # Incumbent 2: greedy independent set in ascending-degree order.
    chosen = 0
    c = 0
    for i in range(m):
        if not nadj[i] & chosen:
            chosen |= 1 << i
            c += 1
    if c > best:
        best = c
    best = [best]

    def expand(candidates, cur):
        # Greedy colouring of the complement: vertices come out grouped by
        # colour, and a vertex coloured k can extend the clique by at most
        # k, which is the pruning bound.  Locals are bound once because
        # this runs at every search node.
        comp_local = comp
        best_local = best
        vs = []
        cs = []
        colour = 0
        uncoloured = candidates
        while uncoloured:
            colour += 1
            avail = uncoloured
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                vs.append(v)
                cs.append(colour)
                uncoloured ^= lsb
                avail &= ~(comp_local[v] | lsb)
        for i in range(len(vs) - 1, -1, -1):
            if cur + cs[i] <= best_local[0]:
                return
            v = vs[i]
            nxt = candidates & comp_local[v]
            if nxt:
                expand(nxt, cur + 1)
            elif cur + 1 > best_local[0]:
                best_local[0] = cur + 1
            candidates &= ~(1 << v)

    expand(full, 0)
    return n - (best[0] + isolated)


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    out_path = None
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        stem = name[:-3] if name.endswith(".in") else name
        out_path = "/output/" + stem + ".out"
    else:
        data = sys.stdin.buffer.read()

    nums = list(map(int, data.split()))
    answers = []
    if nums:
        i = 1
        for _ in range(nums[0]):
            n, m = nums[i], nums[i + 1]
            i += 2
            adj = [0] * n
            for _ in range(m):
                u, v = nums[i], nums[i + 1]
                i += 2
                adj[u] |= 1 << v
                adj[v] |= 1 << u
            answers.append(str(cover_size(n, adj)))
    text = "\n".join(answers)
    if text:
        text += "\n"
    if out_path is not None:
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
