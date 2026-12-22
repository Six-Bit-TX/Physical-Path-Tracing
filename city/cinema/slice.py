"""Extract stress.cu's physics kernels with a compact, order-preserving tile index."""
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[1]
tiles = np.memmap(base/'data/stress/tiles.bin', '<i4', 'r').reshape(-1, 5)
selected = tiles[(abs(tiles[:,0]+84) <= 850)&(tiles[:,1] >= -1920)&(tiles[:,1] <= 1550)]
nt = len(selected)
n = int((selected[:,4]-selected[:,3]).sum())
text = (base/'stress.cu').read_text()
text = text.split('#define CHECKED')[0] + '\n#undef D\n}\n'
text = text[:text.index('// Project a conservative world-space sphere.')] + text[text.index('void tick(){'):]
def replace(before, after, count=1):
    global text
    assert text.count(before)==count, before
    text = text.replace(before, after)
replace('TABLE=1<<28','TABLE=1<<26')
replace('N=112428921, NT=1268251, LIM=12000000',f'N={n}, NT={nt}, LIM=9000000')
replace('struct World {','''// A launch sees a fixed cache window. New indices beyond its upper
// boundary use mapped memory until the next synchronized window slide.
struct BodyStore {
    static constexpr int chunk=131072, capacity=20*chunk;
    Body *storage, *ring;
    int first;
    __device__ __forceinline__ Body& operator[](int k) const {
        if(ring && unsigned(k-first)<capacity)return ring[unsigned(k)%capacity];
        return storage[k];
    }
};
struct World {
    unsigned* original;''')
replace('Body* bodies;', 'BodyStore bodies;')
# Preserve fracture and launch seeds. Compact IDs are strictly monotone, so
# the existing extreme-ID contact pairing gives the same order.
replace('float h=hash(unsigned(id));','unsigned original=s.original[id];\n        float h=hash(original);')
replace('hash(id+', 'hash(original+', 5)
# Replace full neighbor indices with a bitmask and probes into the already
# resident obstacle table. Link coordinates are checked in giant_sim.cuh.
replace('Links* links;', 'unsigned char* edges;')
text=text[:text.index('// Two implementations of exactly')] + text[text.index('template<bool gather,bool local>'):]
replace('unsigned e=gather ? gatherEnergy(s,id,epoch) : s.input[id];','unsigned e=s.input[id];')
k=text[text.index('D unsigned key('):text.index('__global__ void indexCells')]
replace(k,'')
key_lookup=k+"""
D int neighbor(World s,int id,int edge){
    if(!(s.edges[id]&(1<<edge)))return -1;
    short4 p=s.cells[id];
    int x=p.x+(edge==1)-(edge==0);
    int y=p.y+(edge==3)-(edge==2);
    int z=p.z+(edge==5)-(edge==4);
    unsigned b=key(x,y,z)&(TABLE-1);
    for(;;){
        int j=s.table[b];
        if(j<0)return -1;
        short4 a=s.cells[j];
        if(a.x==x && a.y==y && a.z==z)return j;
        b=(b+1)&(TABLE-1);
    }
}
"""
replace('template<bool gather,bool local>',key_lookup+'template<bool gather,bool local>')
replace('for(int j:s.links[id].k)if(j>=0){','for(int edge=0;edge<6;edge++){\n                int j=neighbor(s,id,edge);\n                if(j<0)continue;')
path = base/'build/cinema/stress_slice.cu'
path.parent.mkdir(exist_ok=True, parents=True)
path.write_text('#define PHYSICS_ONLY\n'+text)
print(path,nt,n)
