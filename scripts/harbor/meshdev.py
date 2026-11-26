"""Two-sided surface deviation between an input mesh and a converted output.

Exact point-to-triangle distances (triangles bisected to <=1.5 mm so a KD-tree
over centroids finds the true nearest one). ``compare`` returns a JSON-able
metrics dict; the CLI prints it. Pure numpy + scipy: runs in the mesh2step
image without FreeCAD.

    python3 meshdev.py input.stl output_tess.stl [threshold_mm]
"""
import numpy as np, struct, sys
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

def load_stl(p):
    b = open(p,'rb').read()
    n = struct.unpack('<I', b[80:84])[0]
    if 84+50*n == len(b):
        a = np.frombuffer(b[84:84+50*n], dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]))
        return a['v'].astype(np.float64)
    # ascii
    vs=[l.split()[1:4] for l in b.decode(errors='ignore').splitlines() if l.strip().startswith('vertex')]
    return np.array(vs,float).reshape(-1,3,3)

def closest_pt_tri(p, a, b, c):
    # vectorized Ericson closest point; p,a,b,c: (N,3)
    ab=b-a; ac=c-a; ap=p-a
    d1=(ab*ap).sum(1); d2=(ac*ap).sum(1)
    bp=p-b; d3=(ab*bp).sum(1); d4=(ac*bp).sum(1)
    cp=p-c; d5=(ab*cp).sum(1); d6=(ac*cp).sum(1)
    vc=d1*d4-d3*d2; vb=d5*d2-d1*d6; va=d3*d6-d5*d4
    res=np.empty_like(p)
    den=va+vb+vc; den[den==0]=1e-30
    v=vb/den; w=vc/den
    res[:]=a+ab*v[:,None]+ac*w[:,None]
    m=(va<=0)&((d4-d3)>=0)&((d5-d6)>=0); 
    t=(d4-d3)/np.where((d4-d3)+(d5-d6)==0,1e-30,(d4-d3)+(d5-d6)); res[m]=(b+(c-b)*t[:,None])[m]
    m=(vb<=0)&(d2>=0)&(d6<=0); t=d2/np.where(d2-d6==0,1e-30,d2-d6); res[m]=(a+ac*t[:,None])[m]
    m=(vc<=0)&(d1>=0)&(d3<=0); t=d1/np.where(d1-d3==0,1e-30,d1-d3); res[m]=(a+ab*t[:,None])[m]
    res[(d6>=0)&(d5<=d6)]=c[(d6>=0)&(d5<=d6)]
    res[(d3>=0)&(d4<=d3)]=b[(d3>=0)&(d4<=d3)]
    res[(d1<=0)&(d2<=0)]=a[(d1<=0)&(d2<=0)]
    return res

def bisect(T, maxlen=1.5):
    out=[]; parent=[]; ids=np.arange(len(T))
    while len(T):
        L=np.stack([np.linalg.norm(T[:,1]-T[:,0],axis=1),np.linalg.norm(T[:,2]-T[:,1],axis=1),np.linalg.norm(T[:,0]-T[:,2],axis=1)],1)
        ok=L.max(1)<=maxlen
        out.append(T[ok]); parent.append(ids[ok])
        T=T[~ok]; ids=ids[~ok]; L=L[~ok]
        if not len(T): break
        e=L.argmax(1)
        # rotate so longest edge is v0-v1
        idx=np.stack([(e)%3,(e+1)%3,(e+2)%3],1)
        R=np.take_along_axis(T,idx[:,:,None].repeat(3,2),1)
        m=(R[:,0]+R[:,1])/2
        A=np.stack([R[:,0],m,R[:,2]],1); B=np.stack([m,R[:,1],R[:,2]],1)
        T=np.concatenate([A,B]); ids=np.concatenate([ids,ids])
    return np.concatenate(out), np.concatenate(parent)

class Surf:
    def __init__(s, T0):
        T,s.parent=bisect(T0); s.T0=T0
        s.T=T; s.c=T.mean(1); s.tree=cKDTree(s.c)
        e=np.linalg.norm(T-s.c[:,None],axis=2).max(1); s.rmax=e.max()
        n=np.cross(T0[:,1]-T0[:,0],T0[:,2]-T0[:,0]); s.area=np.linalg.norm(n,axis=1)/2
        s.n=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True)*1,1e-30); s.c0=T0.mean(1)
    def dist(s, P, k=24):
        d,idx=s.tree.query(P,k=k)
        best=np.full(len(P),np.inf); bi=np.zeros(len(P),int)
        for j in range(k):
            I=idx[:,j]; T=s.T[I]
            q=closest_pt_tri(P,T[:,0],T[:,1],T[:,2]); dd=np.linalg.norm(q-P,axis=1)
            m=dd<best; best[m]=dd[m]; bi[m]=I[m]
        return best, s.parent[bi]

def sample(T, density=4.0, rng=np.random.default_rng(0)):
    n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); A=np.linalg.norm(n,axis=1)/2
    cnt=np.maximum(1,np.ceil(A*density)).astype(int)
    ti=np.repeat(np.arange(len(T)),cnt)
    r1=rng.random(len(ti)); r2=rng.random(len(ti)); s=np.sqrt(r1)
    P=T[ti,0]*(1-s)[:,None]+T[ti,1]*(s*(1-r2))[:,None]+T[ti,2]*(s*r2)[:,None]
    return P, ti, A

def clusters(P, mask, link=1.5):
    Q=P[mask]
    if len(Q)==0: return []
    t=cKDTree(Q); pairs=t.query_pairs(link,output_type='ndarray')
    g=coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(len(Q),len(Q)))
    nc,lab=connected_components(g,directed=False)
    return Q,lab,nc


def _side(src, dst, thr):
    P, ti, A = sample(src, density=2.0)
    d, bi = dst.dist(P)
    out = {"samples": int(len(P)), "mean": float(d.mean()),
           "p95": float(np.percentile(d, 95)), "p99": float(np.percentile(d, 99)),
           "p999": float(np.percentile(d, 99.9)), "max": float(d.max()),
           "frac_gt": {str(t): float(np.mean(d > t)) for t in (0.1, 0.2, 0.5, 1.0, 2.0)},
           "clusters": []}
    res = clusters(P, d > thr)
    if res:
        Q, lab, nc = res
        dq = d[d > thr]
        rows = []
        for c in range(nc):
            m = lab == c
            if m.sum() < 3:
                continue
            rows.append({"max": float(dq[m].max()), "n": int(m.sum()),
                         "center": [round(float(x), 2) for x in Q[m].mean(0)],
                         "extent": [round(float(x), 2) for x in (Q[m].max(0) - Q[m].min(0))]})
        rows.sort(key=lambda r: -r["max"] * np.sqrt(r["n"]))
        out["clusters"] = rows[:25]
    return out


def mesh_volume(T):
    return float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6.0)


def compare(inp, out, thr=0.3):
    """Metrics for output triangles ``out`` against input triangles ``inp`` (N,3,3)."""
    SI, SO = Surf(inp), Surf(out)
    lo_i, hi_i = inp.reshape(-1, 3).min(0), inp.reshape(-1, 3).max(0)
    lo_o, hi_o = out.reshape(-1, 3).min(0), out.reshape(-1, 3).max(0)
    vi, vo = mesh_volume(inp), mesh_volume(out)
    d, bi = SI.dist(SO.c0)
    flip = ((SO.n * SI.n[bi]).sum(1) < -0.5) & (d < 0.2)
    return {
        "input_tris": int(len(inp)), "output_tris": int(len(out)),
        "bbox_in": [lo_i.tolist(), hi_i.tolist()], "bbox_out": [lo_o.tolist(), hi_o.tolist()],
        "bbox_max_diff": float(max(np.abs(lo_o - lo_i).max(), np.abs(hi_o - hi_i).max())),
        "area_in": float(SI.area.sum()), "area_out": float(SO.area.sum()),
        "volume_in": vi, "volume_out": vo,
        "volume_err_pct": float(100.0 * (vo - vi) / vi) if vi else None,
        "out_to_in": _side(out, SI, thr), "in_to_out": _side(inp, SO, thr),
        "flipped_area": float(SO.area[flip].sum()),
    }


if __name__ == "__main__":
    import json
    thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    print(json.dumps(compare(load_stl(sys.argv[1]), load_stl(sys.argv[2]), thr), indent=1))
