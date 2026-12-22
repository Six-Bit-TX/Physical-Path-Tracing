"""Generate individual figures, captions, TeX floats, previews and a print proof."""
from extra import *
from pipeline import pipeline, HEIGHT as PIPE_HEIGHT
from pypdf import PdfReader

live=data('live')
assert round(live['event']['fps']/live['full']['fps'],2)==1.04
# File stem, PDF height, drawing routine, caption headline, caption, ACM description.
figs=[
 ('01-query',172,approach,'Which past events can affect a camera view?',
  'C strikes B out of sight at 10.00 s. A camera query at 12.03 s reconstructs that contact from the launch commands. B then hits A at 20.60 s, redirecting A north. Delaying B and C by six seconds prevents this second impact and reduces the number of detached sites from 2,572 to zero. The solver handles one prior contact analytically.',
  'A street diagram links a hidden collision to a visible one. Northward position curves show A turning north on impact. The dashed curve shows B arriving too late after both incoming launches are delayed.'),
 ('02-fracture',180,teaser,'Damage persists as the observer moves.',
  'In a separate MatrixCity run, a sphere 64 m in diameter starts at 30 m/s. Each mechanical anchor carries its optical sites. At the marked frame, 138,228 anchors have broken and 44,298 fragments are moving. The camera returns to the waterfront at 48 s. All 360 return frames match the full reference in RGB8.',
  'An orange sphere rolls through buildings, scattering fragments. The upper trace counts broken anchors over one minute. The lower trace shows the fluctuating number of moving fragments. The vertical line marks the displayed frame.'),
 ('03-pipeline',PIPE_HEIGHT,pipeline,'Physical Path Tracing with a known camera path.',
  'The last camera overlap sets the debris deadline L. Tracing backward through pressure links gives the physics deadline D. At tick 5,116 the planner assigns 49 streets to full dynamics and 326 to reduced dynamics, skipping 649. The GPU advances the shared state by four ticks and renders the next view. Insets show the matching reference frames.',
  'The camera path and street network feed the backward planner. Its street-by-time mask splits the current batch into two GPU queues. Both advance ball motion, fracture and pressure. Only the orange queue tracks loose debris. The updated state feeds the next batch and the nearest-hit renderer.'),
 ('04-deadlines',179,mechanism,'How much history does the waterfront need?',
  'The camera overlaps 49 streets. Another 518 can affect them through a shuffled, synthetic pressure chain. The solver skips 457 streets. Each hop away from street 481 in chain order shortens the required history by 8 s. Loose grains cannot affect balls or transmit pressure here.',
  'The city map distinguishes visible streets, potential sources of pressure and skipped streets. An inset enlarges the camera footprint. For street 481 and its neighbors, the required duration forms a staircase from 85.33 seconds to zero.'),
 ('05-intervention',137,intervention,'Silencing offscreen streets changes visible motion.',
  'Mint outlines mark reference positions at 85.33 s. Four pixels first differ at 8.03 s. Across 98 balls, the final mean and maximum absolute errors are 28.86 and 59.74 m. Planned PPT retains pressure and matches all 394,944,000 reference samples over 2,560 frames.',
  'In two aligned overhead crops, balls no longer coincide with their reference outlines when offscreen pressure is removed. After the eight-second delay, the maximum and mean errors grow to 59.74 and 28.86 meters at the last observation.'),
 ('06-scaling',164,scaling,'Scaling with activity and time.',
  'One 64 m district is observed. Each district adds scenery and a queue of 128 balls. Regional PPT advances reachable districts for the full duration. At 1,024 districts and 10,240 ticks, Event PPT yields an 8.51× speedup over indexed full for batched physics. A separate live run with rendering and readback gives 1.04×. Plots show medians and ranges over three trials. Dots in (c) show the trials.',
  'Two line plots vary active district count and duration separately. Indexed full is fastest for one district. The five cumulative changes reduce batched physics from 525.43 to 61.72 milliseconds, with most of the gain in the first two changes.'),
 ('07-coverage',217,coverage,'The advantage depends on the observation.',
  'Orange marks the known camera paths. The first four use 363 × 425 images, the quarter map 1,452 × 1,700 and the whole city 2,904 × 3,400. The fixed region advances all 2,048 lane-constrained balls but limits debris to streets seen during the recording. Bars and ratios use median GPU time over 10,240 ticks, excluding setup, readback and encoding. Dots and whiskers show four trials and their range.',
  'Six requested views compare full, fixed-region and planned simulation. Planned speedup over full is 3.31 at the waterfront, 2.82 for a late cut, 2.32 for four districts, 2.47 for a scan, 1.36 for a quarter map and 0.95 for the entire map.'),
 ('S1-fidelity',142,fidelity,'Whole-frame PSNR can hide missing debris.',
  'Both simplified controls exceed 25 dB over the whole city. Both fall below the threshold on the union of pixels that differ from the intact city in either the full or the debris-free run. Scores pool all 2,560 uncompressed images. The selected busy crop illustrates the local differences. The dashed line marks 25 dB.',
  'A full crop, a crop with debris removed and a sixfold amplified difference accompany pooled PSNR. Omitting debris scores 35.04 dB globally and 17.34 dB on changed pixels. A static image scores 29.97 and 12.27 dB.'),
 ('S2-latency',150,latency,'A camera cut reveals the cost of deferred work.',
  'The camera jumps at tick 9,220. On-demand replay takes 183.68 ms at the cut. Limiting lag to 252 ticks reduces this to 1.91 ms and raises total GPU time from 0.64 to 2.82 s. The worst bounded frame takes 44.05 ms. Filled marks show medians, circles show three trials and the dashed line marks 30 Hz.',
  'A logarithmic plot compares the frame time at a camera cut. A linear plot compares total time over the sequence. On-demand replay has the lowest median total time but stalls on the first new frame.'),
]

def lines_for(i,z=9.35):
    stem,h,fn,lead,body,alt=figs[i]
    n=stem[:2] if stem.startswith('S') else str(i+1)
    lead=f'Fig. {n}.  '+lead
    lines=[[]]
    for font,text in [('TB',lead),('T',body)]:
        for word in text.split():
            space=width(' ',z,'T') if lines[-1] else 0
            offset=sum(v for _,_,v in lines[-1])
            size=width(word,z,font)
            if offset+space+size>W:
                lines.append([]);space=0
            lines[-1].append((font,word,space+size))
    return lines

def caption(i,base,z=9.35):
    lines=lines_for(i,z)
    for k,words in enumerate(lines):
        x=0
        left=W-sum(w for _,_,w in words)
        sep=left/(len(words)-1) if k<len(lines)-1 and len(words)>1 else 0
        for font,word,w in words:
            x+=w
            txt(x,base+11.25*k,word,z,font,'#14171B','r')
            x+=sep

def proof():
    file=PDF/'Physical-Path-Tracing-Figures.pdf'
    sheets=[
        ([0,1], 'Observation and contact', 566),
        ([2,3,4], 'Algorithm and causal intervention', 760),
        ([5,6], 'Scaling and camera coverage', 620),
        ([7,8], 'Supplementary figures', 515),
    ]
    init(file,612,sheets[0][-1],'Physical Path Tracing | Figure proof')
    for pg,(indices,heading,ht) in enumerate(sheets):
        draw.H=ht
        draw.C.setPageSize((612,ht))
        draw.C.bookmarkPage('sheet'+str(pg))
        draw.C.addOutlineEntry(heading,'sheet'+str(pg))
        place(54,0)
        txt(0,32,'Physical Path Tracing',11,'TB')
        txt(W,32,heading,10,'TI',ink,'r')
        line(0,39,W,39,ink,.5)
        heights=[figs[i][1]+6+11.25*len(lines_for(i)) for i in indices]
        y=55
        gap=(ht-45-y-sum(heights))/(len(indices)-1)
        assert gap>8,(heights,gap)
        print(heading,'gap',gap)
        for i,total in zip(indices,heights):
            stem,h,fn,lead,body,alt=figs[i]
            place(0,y);fn();restore()
            caption(i,y+h+13)
            y+=total+gap
        txt(W/2,ht-21,pg+1,9,'T',muted,'c')
        restore()
        if pg+1<len(sheets): page()
    finish()
    assert len(PdfReader(file).pages)==len(sheets)

def tex(i):
    stem,h,fn,lead,body,alt=figs[i]
    env='teaserfigure' if i==0 else 'figure*'
    def escape(s):
        if stem=='03-pipeline':
            s=s.replace('deadline L.', 'deadline $L$.').replace('deadline D.', 'deadline $D$.')
        return s.replace('×',r'$\times$').replace('%',r'\%').replace('&',r'\&')
    return '\n'.join([r'\begin{'+env+'}'+('' if not i else '[t]'),r'  \centering',
                       r'  \includegraphics[width=\textwidth]{pdf/'+stem+'.pdf}',
                       r'  \caption{\textbf{'+escape(lead)+'} '+escape(body)+'}',
                       r'  \Description{'+escape(alt)+'}',r'  \label{fig:ppt-'+stem.split('-')[1]+'}',
                       r'\end{'+env+'}',''])

def main():
    (OUT/'tex').mkdir(parents=True,exist_ok=True)
    for i,(name,h,fn,lead,body,alt) in enumerate(figs):
        file=PDF/(name+'.pdf')
        init(file,W,h,lead)
        fn();finish()
        (OUT/'tex'/(name+'.tex')).write_text(tex(i))
        assert len(PdfReader(file).pages)==1
        if name=='03-pipeline':
            (OUT/'svg').mkdir(exist_ok=True)
            subprocess.run(['pdftocairo','-svg',str(file),str(OUT/'svg'/(name+'.svg'))],check=True)
        subprocess.run(['pdftoppm','-png','-r','300','-singlefile',str(file),str(PNG/name)],check=True)
    (OUT/'captions.md').write_text('# Physical Path Tracing\n\n'+'\n\n'.join(
        f'**Figure {name[:2] if name.startswith("S") else i+1}. {lead}** {body}' for i,(name,h,fn,lead,body,alt) in enumerate(figs))+'\n')
    proof()

if __name__=='__main__': main()
