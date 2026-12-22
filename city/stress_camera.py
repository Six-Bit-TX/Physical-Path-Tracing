"""Northbound waterfront course. Distances are metres and FOV is horizontal."""

X = -84
GROUND = .61

# Start at least 12 m of travel before the first structural contact. These
# positions include the waterfront and its ideal level support over the water.
_Y = {16: -1056, 32: -1059, 64: -1067, 128: -1077, 256: -1115,
      512: -1173, 1024: -1258}

# Fixed viewpoints in open areas near the highway and northern approach.
# Rows are diameters and columns are launch speeds in metres per second.
_STREET_B = {16: {30: -188, 40: 110},
             32: {30: -225, 40: 82},
             64: {30: -252, 40: 68}}


def start_y(diameter):
    return _Y[diameter]


def pose(frame, diameter, speed, ball_y):
    """Return eye, target and HFOV for a 30 Hz output frame. Only chase tracks y."""
    r = diameter / 2
    z = GROUND + r
    if frame < 360 or frame >= 1440:
        # Look along the first waterfront facade. The return uses the same
        # lens and transform, even if the ball took longer than expected.
        if diameter <= 64:
            # Frame the run-up and look into the breach from the waterfront.
            return [X - 1.55*r, start_y(diameter) - 5*r, z + .60*r,
                    X - .35*r, -982, z - .10*r, 52]
        return [X - 2.5*r, -1030 - 1.95*r, 12 + 2.3*r,
                X, -982, .8*r, 74]

    if frame < 1080:
        y = float(ball_y)
        if diameter <= 64:
            # Stay below overhanging facades, inside the swept cross section.
            if speed >= 30:
                # Limit the line of sight through debris in the wake.
                return [X + .10*r, y - 2.48*r, z + .25*r,
                        X, y + .25*r, z, 92]
            return [X + .24*r, y - 3.35*r, z + .46*r,
                    X, y + .35*r, z, 80]
        return [X + 1.35*r, y - 2.1*r, z + 2.65*r,
                X, y + .25*r, z - .10*r, 76]

    # Fast small balls roll beneath several intact roofs during this shot.
    # Look north down their wake from an elevated position below the roofs.
    if speed in _STREET_B.get(diameter, {}):
        y = _STREET_B[diameter][speed]
        aim, fov = (7*r, 56) if diameter <= 32 else (4*r, 72)
        return [X + .2*r, y, z + .56*r, X, y + aim, z, fov]

    # Otherwise B looks west across the route. Aim near the middle of the shot
    # from the free-rolling travel distance at t=42s. Use a wider shot for
    # fast launches and bias the small-ball view toward the near intersection
    # to allow for impact losses. No future positions enter this calculation.
    travel = speed * (1 - .99993**(42*120)) / (.00007*120)
    y = start_y(diameter) + travel * (1 - .055*(16/diameter)**2)
    if diameter <= 64:
        # A steep view into the street avoids intervening rooftops. The ball
        # can still pass under intact upper floors between intersections.
        return [X + 7, y - 1, z + 8*speed, X, y, z, 78]
    if diameter == 128:
        return [X + 1.2*r, y - .25*r, z + max(8*speed, 3.2*r),
                X, y, z, 76]
    return [X + max(5*speed, 2.55*r), y - .65*r, z + max(7.5*speed, 2.5*r),
            X, y, z, 76]
