"""Audit a full 30 fps giant.py frame log. Standard library only, no GPU.

The opening test encloses all 2,048 districts, including any quarter-turn
rotation. Clearance uses straight segments between recorded poses. Smoothness
limits are editorial checks for this camera, not physical speed limits.
"""
import argparse
import csv
from itertools import product
from math import atan2, degrees, dist, hypot, inf, isfinite
from pathlib import Path

FPS, FRAMES = 30, 5400
L, X, Y, Z, R = 3072, -84, -320, 512.61, 512
CORNERS = tuple(product((X-32.5*L, X+31.5*L), (Y-16.5*L, Y+15.5*L), (-2, Z+R)))
ROTATIONS = ((0,1), (-1,0), (0,-1), (1,0))
FIELDS = 'x y z fx fy fz rx ry rz ux uy uz focal ball_y'.split()


def sub(a,b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def dot(a,b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def cross(a,b):
    x,y,z = a
    u,v,w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


def angular_velocity(old, new):
    # Axis-angle logarithm of the relative rotation. The antisymmetric
    # part stays accurate when the frame-to-frame rotation is very small.
    v = tuple(map(sum, zip(*(cross(a,b) for a,b in zip(old,new)))))
    angle = degrees(atan2(hypot(*v), sum(dot(a,b) for a,b in zip(old,new))-1))
    if angle > 90:
        raise ValueError('Sudden camera reversal')
    factor = angle*FPS / (hypot(*v) or 1.)
    return tuple(x*factor for x in v)


def margin(eye, basis, focal, width, height):
    """Minimum signed distance in pixels to a film edge for the world bounds."""
    fw, right, up = basis
    edge = inf
    for corner in CORNERS:
        d = sub(corner,eye)
        z = dot(d,fw)
        if z <= 0:
            return -inf
        edge = min(edge, width/2 - focal*abs(dot(d,right))/z,
                   height/2 - focal*abs(dot(d,up))/z)
    return edge


def gap(start, end, y0, y1):
    """Smallest eye-to-surface distance over one linear exposure interval."""
    # Each ball fits within its own square. Each eye segment is shorter
    # than one half tile in x and y. Only the nearest tile at the midpoint
    # and its 8 neighbors can intersect. Check every allowed rotation.
    i0 = round(((start[0]+end[0])/2-X)/L)
    j0 = round(((start[1]+end[1])/2-Y)/L)
    if max(abs(end[0]-start[0]),abs(end[1]-start[1])) > L/2:
        raise ValueError('Camera moved more than half a district in one frame')
    best = [inf, inf]
    for i in range(max(-32,i0-1), min(32,i0+2)):
        for j in range(max(-16,j0-1), min(16,j0+2)):
            x,y = X+i*L, Y+j*L
            other = bool(i or j)
            for a,b in (ROTATIONS if other else ROTATIONS[:1]):
                p = sub(start,(x+a*(y0-Y), y+b*(y0-Y), Z))
                q = sub(end,(x+a*(y1-Y), y+b*(y1-Y), Z))
                d = sub(q,p)
                u = min(1.,max(0.,-dot(p,d)/(dot(d,d) or 1.)))
                r = hypot(p[0]+u*d[0],p[1]+u*d[1],p[2]+u*d[2])-R
                best[other] = min(best[other],r)
    return best


def audit(rows, height=1080, require_local=False):
    width = height*16//9
    peaks = {name:(0.,0) for name in ('angular speed','angular acceleration',
                                    'relative speed','relative acceleration')}
    minima = [(inf,0), (inf,0)]
    outside = []
    full_view = count = 0
    max_error = 0.
    for f,row in enumerate(rows):
        if int(row['frame']) != f or int(row['tick']) != round((f+1)*4/3):
            raise ValueError(f'Time discontinuity at frame {f}')
        values = [float(row[k]) for k in FIELDS]
        if not all(map(isfinite,values)):
            raise ValueError(f'Nonfinite camera data at frame {f}')
        eye, fw, right, up = (values[i:i+3] for i in range(0,12,3))
        basis = (fw,right,up)
        focal, ball_y = values[-2:]
        if 'dt' in row:
            # The lens and renderer use the same sub-tick extrapolation.
            dt, speed = float(row['dt']), float(row['speed'])
            target = ((f+1)*4/3 - int(row['tick']))/120
            if not isfinite(dt*speed) or abs(dt-target) > 1e-8:
                raise ValueError(f'Invalid sub-tick offset at frame {f}')
            ball_y += dt*speed
        if focal <= 0 or abs(ball_y-Y)+R >= L/2 or eye[2] <= 0:
            raise ValueError(f'Invalid lens, district placement or altitude at frame {f}')
        error = max(dist(cross(right,fw),up), abs(dot(fw,right)),
                    *(abs(hypot(*v)-1) for v in basis))
        if error > 1e-5:
            raise ValueError(f'Invalid camera basis at frame {f}')
        max_error = max(error,max_error)
        if f == full_view:
            border = margin(eye,basis,focal,width,height)
            if f == 0:
                initial = border
                if border < 0 or fw[2] > -.99999:
                    raise ValueError(f'Opening is not top down or clips the world ({border:.1f} px)')
            if border >= 0:
                full_view += 1
        if eye[2] < Z+R and max(abs(eye[0]-X),abs(eye[1]-Y)) > L/2:
            if not outside or outside[-1][1] != f-1:
                outside.append([f,f])
            outside[-1][1] = f
        if f == 0:
            last_eye, last_y = eye, ball_y
        for j,g in enumerate(gap(last_eye,eye,last_y,ball_y)):
            if g <= 0:
                raise ValueError(f'Eye intersects a ball near frame {f}')
            minima[j] = min(minima[j],(g,f))
        if f:
            omega = angular_velocity(last_basis,basis)
            velocity = tuple(t*FPS for t in sub(eye,last_eye))
            scale = dist(eye,(X,ball_y,Z))
            # Normalizing translation by distance allows a rapid aerial zoom.
            measures = (hypot(*omega), dist(omega,last_omega)*FPS if f>1 else 0.,
                        hypot(*velocity)/scale, dist(velocity,last_velocity)*FPS/scale if f>1 else 0.)
            for name,value in zip(peaks,measures):
                if value > peaks[name][0]:
                    peaks[name] = (value,f)
            last_velocity,last_omega = velocity,omega
        last_eye,last_y,last_basis = eye,ball_y,basis
        count += 1
    if count != FRAMES:
        raise ValueError(f'Expected {FRAMES} frames, got {count}')
    print(f'{count} frames, {count/FPS:.1f} s, 7,200 ticks. Maximum basis error {max_error:.2g}')
    print(f'All 2,048 districts framed for {full_view/FPS:.2f} s. Initial margin {initial:.1f} px')
    for name,(value,f) in zip(('Hero','Other district'),minima):
        print(f'{name} minimum clearance {value:.2f} m near {f/FPS:.2f} s')
    for name,unit,limit in zip(peaks,('deg/s','deg/s²','1/s','1/s²'),(30.,30.,.8,2.)):
        value,f = peaks[name]
        print(f'Peak {name} {value:.3f} {unit} at {f/FPS:.2f} s')
        if value > limit:
            raise ValueError(f'{name} exceeds {limit} {unit}')
    if outside:
        spans = ', '.join(f'{a/FPS:.2f}–{b/FPS:.2f} s' for a,b in outside)
        message = 'Low eye outside hero district at '+spans
        if require_local:
            raise ValueError(message)
        print('Warning:',message)
    else:
        print('All low eye positions stay inside the hero district.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, nargs='?', default=Path('build/cinema/giant.csv'))
    parser.add_argument('--height', type=int, default=1080, help='Same as giant.py --height')
    parser.add_argument('--require-local', action='store_true', help='Fail for low shots beyond the hero tile')
    args = parser.parse_args()
    with args.log.open() as stream:
        audit(csv.DictReader(stream), args.height, args.require_local)
