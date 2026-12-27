"""Where the battlefield of the quarry (map 28) lies: on the mountain of Bustoke (map 7), at the end of the road that leaves the village in
the east. The road climbs on to the top of the quarry's first stairs. Heights along the border of the two are read off the quarry as levels.py builds it."""
AT, WIDE, DEEP = (42, 30), 24, 32                         # its left top square, in squares of the village; how much of it is mountain
LEFT = [12.2, 12.2, 12.2, 11.22, 9.81, 9.59, 8.98, 8.4, 7.42, 7.38, 6.7, 6.1, 5.48, 5.57, 4.87, 4.24, 3.7, 3.49, 2.47, 1.67, 1.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
RIGHT = [12.2, 12.2, 12.2, 12.2, 12.2, 12.2, 10.91, 9.63, 8.61, 7.47, 7.34, 6.57, 6.08, 5.65, 5.82, 5.03, 4.47, 4.03, 3.89, 3.08, 2.9, 2.92, 2.83, 2.06, 1.5, 0.96, 0.0, 0.0]
TOP = 12.2
STAIRS = 6                                                # the column of those stairs, in squares of the quarry


def inside(x, y):
    return (x >= 0) & (x < WIDE) & (y >= 0) & (y < DEEP)


def edge():
    """Corners of squares along its border, and their heights."""
    x, y = AT
    for i in range(WIDE + 1):
        yield x + i, y, TOP
    for j in range(DEEP):                                 # past the end of the list the ground is level
        yield x, y + j, LEFT[j] if j < len(LEFT) else 0
        yield x + WIDE, y + j, RIGHT[j] if j < len(RIGHT) else 0
