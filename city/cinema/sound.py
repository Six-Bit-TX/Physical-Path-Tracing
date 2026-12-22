"""Synthesize the Giant's ambient stereo sound from the 1024 m stress log.

Run from city/ with python3 -B cinema/sound.py. No recordings or music.
Each original row covers three of the 5400 movie frames. The simulation
drives the timing and intensity of events, while their timbre, stereo
positions and room tails are artistic choices rather than measured acoustics.
"""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt, oaconvolve, find_peaks

SR, HZ = 48000, 10
OUT = Path('build/cinema/giant.wav')
R = np.random.default_rng(102440)
log = np.genfromtxt('reports/stress/1024_40/ppt.csv',delimiter=',',names=True)
assert np.array_equal(log['frame'],np.arange(1800))
n = len(log)*SR//HZ
t = np.arange(len(log))/HZ
mid = np.arange(n,dtype='f')/SR
scene = np.zeros((2,n),np.float32)

def rate(name):
    count = np.diff(log[name], prepend=0.)
    assert count.min() >= 0
    return count/count.max()

def smooth(t, a, b):
    u = np.clip((t-a)/(b-a),0.,1.)
    return u*u*(3-2*u)

def drift(seconds):
    ticks = np.arange(0,180+seconds,seconds)
    return np.interp(t,ticks,R.uniform(.57,1.28,len(ticks)))

def noise(lo,hi,size):
    # Discard startup to keep short debris transients from swelling late.
    sos = butter(2,(lo,hi),fs=SR,btype='bandpass',output='sos')
    y = sosfilt(sos,R.standard_normal(size+1600,dtype=np.float32))[1600:].astype('f')
    return y/max(y.std(),1e-7)

def bed(lo,hi,amp,width):
    env = np.interp(mid,t,amp).astype('f')
    mono = np.sqrt(1-width*width)*env*noise(lo,hi,n)
    for k in (0,1):
        scene[k] += mono+env*width*noise(lo,hi,n)

def put(stereo,start,voice,pan):
    for k,sign in enumerate((-1,1)):
        i=round((start-.00032*pan*sign)*SR)
        if i<0 or i>=n:
            continue
        length=min(len(voice),n-i)
        stereo[k,i:i+length] += voice[:length]*np.sqrt(.5+sign*.42*pan)

def burst(lo,hi,dur,rise,decay):
    x=np.arange(round(SR*dur))/SR
    return noise(lo,hi,len(x))*(1-np.exp(-x/rise))*np.exp(-x/decay)

def fracture(events,at,gain,pan):
    # Brittle opening snap followed by concrete crushing, fragments shedding,
    # low displacement, and a broad, damped structural tail.
    scale=R.uniform(.72,1.25)
    d=2.7*scale
    b=burst(31,68,d,.036,.55*scale)*.70
    b+=burst(68,161,d,.047,.38*scale)*.54
    b+=burst(153,375,d,.008,.26*scale)*.64
    b+=burst(380,1060,d,.002,.12*scale)*.47
    b+=burst(850,3850,d,.001,.057*scale)*.31
    x=np.arange(len(b))/SR
    f=R.uniform(32,45)
    phase=2*np.pi*f*(x-.125*np.exp(-x/.132))
    b+=.76*np.sin(phase)*(1-np.exp(-x/.011))*np.exp(-x/(.34*scale))
    put(events,at,gain*b,pan*.64)
    for j in range(R.integers(5,13)):
        delay=.018+R.exponential(.29)
        tail=burst(180,670,.39,.002,.075)+.57*burst(740,3640,.39,.0006,.026)
        put(events,at+delay,gain*.21*tail*np.exp(-delay),R.uniform(-1,1))
    put(events,at+.13,gain*.36*burst(90,980,2.5,.20,.66),-pan)

def reflections(events):
    global scene
    for chan in [0,1]:
        for delay,gain in [(.077,.19),(.141,.13),(.252,.095),(.38,.056)]:
            i=int((delay+R.uniform(-.011,.011))*SR)
            scene[chan,i:] += events[1-chan,:-i]*gain
        x=np.arange(3*SR)/SR
        ir=noise(85,2080,len(x))*np.exp(-x/.55)*np.minimum(1.,x/.084)
        ir*=.30/np.linalg.norm(ir)
        scene[chan]+=oaconvolve(events[chan]+events[1-chan]*.21,ir.astype('f'))[:n]
    scene+=events

def rubble():
    events=np.zeros_like(scene)
    score=.52*broken+.26*work+.13*direct+.09*contacts
    peaks=find_peaks(gaussian_filter1d(score,1.25),distance=48,prominence=.022)[0]
    # Include the peak fracture interval, which trails peak work by half a second.
    peaks=np.unique(np.r_[peaks, np.argmax(broken)])
    print('Featured collapses (s)',peaks/HZ)
    for j in peaks:
        amp=.30*score[j]**.67 * presence[j]
        fracture(events,t[j],amp,R.uniform(-.79,.79))
    # Follow individual load spikes between the major impacts.
    detail=score-gaussian_filter1d(score,5)
    for j in find_peaks(detail,distance=6,prominence=.011)[0]:
        amp=.075*presence[j]*np.sqrt(score[j])*R.uniform(.72,1.17)
        knock=burst(68,218,.94,.012,.19)+.7*burst(200,880,.94,.0008,.068)
        knock+=.36*burst(730,4780,.94,.00065,.023)
        put(events,t[j]+R.uniform(0,.1),knock*amp,R.uniform(-.8,.8))

    # Sparse clatter follows the obstacle-hit counter and remains after a
    # fracture peak. The high-frequency component falls off on wide shots.
    counts=R.poisson((3.8*hits+2.6*direct+3.2*broken)*presence/HZ)
    for j in np.repeat(np.arange(len(t)),counts):
        size=R.uniform(.5,1.8)
        amp=.036*R.uniform(.18,1.)**2*presence[j]
        high=burst(950/size,5300/size,.17,.00065,.014*size)
        grit=burst(220/size,740/size,.17,.0015,.037*size)+high*.48
        at=t[j]+R.uniform(0,.1)
        pan=R.uniform(-1,1)
        put(events,at,grit*amp,pan)
        if R.random()<.33:
            put(events,at+R.uniform(.039,.21),grit*amp*.52,pan*.93)
    reflections(events)

# The strength of low rolling texture follows speed and load. The dense debris
# wash follows secondary impacts rather than an ever-increasing fracture count.
broken=rate('broken')
direct=rate('direct')
work=rate('ball_work_J')
contacts=rate('contacts')
hits=rate('obstacle_hits')
motion=log['moving']/log['moving'].max()
speed=log['speed']/log['speed'][0]
presence=.085+.915*smooth(t,4,36)*(1-.91*smooth(t,167,180))

def render():
    wind=(1.26-.76*presence+.67*np.exp(-((t-19)/6.3)**2))*drift(4.7)
    bed(68,221,.011*wind,.62)
    bed(197,740,.006*wind*drift(1.2),.87)
    bed(670,3470,.0029*wind*drift(1.8),.83)
    shell=(.48*speed+.42*np.sqrt(work)+.15)*presence
    bed(29,64,.042*shell*drift(.84),.12)
    bed(62,127,.020*shell*drift(.41),.24)
    bed(137,255,.0087*shell*drift(.35),.54)
    bed(280,440,.0045*shell*drift(.75),.48)
    # Roughly a half-turn in three minutes. Avoid a looping tread rhythm.
    bed(90,430,.015*np.sqrt(broken)*presence*drift(.26),.76)
    bed(397,1250,.010*np.sqrt(contacts)*presence*drift(.23),.78)
    bed(1250,4500,.0052*np.sqrt(hits)*presence**2*drift(.33),.83)
    bed(480,1540,.006*motion*presence*drift(1.32),.82)
    bed(1780,6300,.0028*motion*presence*drift(.19),.87)
    rubble()
    # Smooth saturation for short impact peaks. Keep stereo balance intact.
    peak=np.max(np.abs(scene),axis=0)
    scene[:] *= .825*np.tanh(peak*1.98)/np.maximum(peak,1e-8)
    scene[:] *= np.sin(np.pi/2*np.clip(np.minimum(mid/2.,(180-mid)/3.2),0,1))
    assert scene.shape==(2,8640000) and np.isfinite(scene).all()
    OUT.parent.mkdir(exist_ok=True,parents=True)
    wavfile.write(OUT,SR,np.round(32767*scene.T).astype('<i2'))
    for a,b in [(0,15),(20,30),(35,65),(74,81),(90,110),(150,165),(170,180),(0,180)]:
        z=scene[:,a*SR:b*SR]
        print(a,b,'dBFS rms/peak',np.round(20*np.log10([np.sqrt(np.mean(z*z)),np.abs(z).max()]),2))

if __name__=='__main__':
    render()
