"""Host for the libuipc Metal engine: one strain-limiting cloth shell with affine-body colliders."""
from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from uipc import view


def attr(collection, name, default=None):
    slot = collection.find(name)
    return np.asarray(slot.view()) if slot is not None else default


def scalar(collection, name, default=None):
    value = attr(collection, name)
    return value.ravel()[0].item() if value is not None else default


def write(collection, name, data):
    a = view(collection.find(name))
    a[:] = np.asarray(data).reshape(a.shape)


def index_attr(collection, key, value):
    if collection.find(key) is None:
        collection.create(key, int(value))
    write(collection, key, value)


def pair(a):
    hi = a.astype("f4")
    return np.stack((hi, a-hi), axis=-1).astype("f4")


def dofs(m):
    return np.c_[m[:, :3, 3], m[:, :3, :3].reshape(-1, 9)]


def matrices(q, velocity=False):
    a = np.zeros((len(q), 4, 4))
    a[:, :3, 3] = q[:, :3]
    a[:, :3, :3] = q[:, 3:].reshape(-1, 3, 3)
    a[:, 3, 3] = 0 if velocity else 1
    return a


def blocks(ids, h, vertices):
    """Expand the upper triangle of element blocks and mirror off-diagonal blocks."""
    i, j = np.triu_indices(ids.shape[1])
    u = (3*ids[:,i,None,None]+np.arange(3)[None,None,:,None])
    v = (3*ids[:,j,None,None]+np.arange(3)[None,None,None,:])
    u, v = np.broadcast_arrays(u, v)
    off = i != j
    return sparse.coo_matrix((np.r_[h.ravel(),h[:,off].ravel()],
        (np.r_[u.ravel(),v[:,off].ravel()],np.r_[v.ravel(),u[:,off].ravel()])),
        shape=(3*vertices,3*vertices)).tocsr()


def hinges(tri, edges, x):
    opposite = defaultdict(list)
    for a,b,c in tri:
        for u,v,w in ((a,b,c),(b,c,a),(c,a,b)):
            opposite[tuple(sorted((u,v)))].append(w)
    ids, keep = [], []
    for i,(u,v) in enumerate(edges):
        sides = opposite[tuple(sorted((u,v)))]
        if len(sides)==2:
            ids.append([min(sides),u,v,max(sides)])
            keep.append(i)
    ids = np.asarray(ids, dtype="i4").reshape(-1,4)
    a,b,c,d = x[ids].transpose(1,0,2)
    e = c-b
    n, m = np.cross(e,a-b), np.cross(d-b,e)
    l = np.linalg.norm(e,axis=1)
    angle = np.arctan2((np.cross(n,m)*e).sum(axis=1)/l,(n*m).sum(axis=1))
    return ids, angle, 6*l*l/(np.linalg.norm(n,axis=1)+np.linalg.norm(m,axis=1)), keep


def mas_layout(parts, edges, bodies):
    """Order by mesh_part then real vertex. Aggregate connected lanes within each bank."""
    parts=np.asarray(parts,dtype=int)
    if not len(parts) or parts.min()<0:
        raise ValueError("MAS requires a partition covering the cloth")
    order=np.argsort(parts,kind="stable")
    groups,start,count=np.unique(parts[order],return_index=True,return_counts=True)
    if count.max()>16:
        raise ValueError("MAS partition exceeds bank size")
    nodes=np.empty_like(parts)
    nodes[order]=np.repeat(16*np.arange(len(groups))-start,count)+np.arange(len(parts))
    mapping=[nodes.copy()]
    offset=0
    size=16*len(groups)
    levels=2
    while size>16:
        size=((size//16+15)//16)*16
        levels+=1
    for _ in range(levels-1):
        size=1+nodes.max()
        left,right=nodes[edges].T
        keep=left//16==right//16
        adj=sparse.coo_matrix((np.ones(keep.sum(),"u1"),(left[keep],right[keep])),shape=(size,size))
        _,labels=connected_components(adj,directed=False)
        # Padded lanes are absent from the CUDA component prefix sum.
        _,relabel=np.unique(labels[nodes],return_inverse=True)
        offset+=16*((size+15)//16)
        nodes=relabel
        mapping.append(offset+nodes)
    mapping=np.array(mapping,"u4")
    banks=int(mapping.max())//16+1
    offsets=np.r_[0,np.cumsum(np.bincount(mapping.ravel(),minlength=16*banks))].astype("u4")
    vertices=(np.argsort(mapping.ravel(),kind="stable")%len(parts)).astype("u4")
    layout=np.array([3*len(parts)+12*bodies,len(parts),levels,banks,bodies,12*bodies,0],"u4")
    return layout,mapping,offsets,vertices


def material_slots(triangles, hinges, drive, nb, nv, fo, body_fixed):
    nd=12*nb+3*nv
    ao = 0 if fo else 3*nv
    keys, fields = [], []
    def emit(key, field):
        key, field = np.broadcast_arrays(key, field)
        keys.append(key.ravel().astype('i8'))
        fields.append(field.ravel().astype('u4'))
    def block(lo, hi, v):
        x = 3*lo[:,None]+np.arange(3)
        y = 3*hi[:,None]+np.arange(3)
        emit(nd*x[:,:,None]+y[:,None,:],v)
        j = hi != lo
        emit(nd*y[j,None,:]+x[j,:,None],v[j])
    def indexes(family, n, stride):
        return np.arange(n*stride,dtype='u4').reshape(n,stride) + np.uint32(family<<28)
    fd = indexes(0,nv,4)
    x = fo+np.arange(nv*3).reshape(-1,3)
    emit(nd**2+x,fd[:,:3]); emit(nd*x+x,fd[:,3,None])
    for family, ids, n in ((1,triangles,3),(2,hinges,4)):
        a,b = np.triu_indices(n)
        fd = indexes(family,len(ids),3*n+9*len(a))
        emit(nd**2+fo+3*ids[:,:,None]+np.arange(3),fd[:,:3*n].reshape(-1,n,3))
        r,c = (ids[:,a]+fo//3).ravel(),(ids[:,b]+fo//3).ravel()
        h = fd[:,3*n:].reshape(-1,3,3)
        h = h.swapaxes(1,2) if n==4 else np.where((r>c)[:,None,None], h.swapaxes(1,2), h)
        block(np.minimum(r,c),np.maximum(r,c),h)
    ids = np.r_[np.arange(nb),np.arange(nb),drive]
    fd = indexes(3,len(ids),156)[~body_fixed[ids]]
    x = ao+12*ids[~body_fixed[ids],None]+np.arange(12)
    emit(nd**2+x,fd[:,:12]); emit(nd*x[:,:,None]+x[:,None,:],fd[:,12:].reshape(-1,12,12))
    return keys, fields, ao+12*np.flatnonzero(body_fixed)[:,None]+np.arange(12)


def material_pattern(triangles, hinges, drive, nb, nv, fixed):
    nd=12*nb+3*nv
    keys,fields,axis=material_slots(triangles,hinges,drive,nb,nv,12*nb,fixed)
    raw=np.concatenate(keys)
    all_keys=np.r_[raw,(axis*nd+axis).ravel(),nd**2+np.arange(nd)]
    order=np.argsort(all_keys,kind='stable')
    unique,first=np.unique(all_keys[order],return_index=True)
    rank=np.empty_like(order);rank[order]=np.arange(len(order))
    routes=np.column_stack((rank[:len(raw)],np.concatenate(fields)))
    template=np.zeros((len(order),4),'f4')
    template[rank[len(raw):len(raw)+axis.size],:]=[1,0,1,0]
    template[rank[:len(raw)]]=np.nan
    cutoff=np.searchsorted(unique,nd**2)
    r,c=np.divmod(unique[:cutoff],nd)
    ids,into=np.unique((r//3)*(nd//3)+c//3,return_inverse=True)
    br,bc=np.divmod(ids,nd//3)
    scatter=np.full((len(ids),9),0xffffffff,'u4')
    scatter[into,3*(r%3)+c%3]=np.arange(len(r))
    return dict(routes=routes.astype("u4"),terms=template,
        termOffsets=np.r_[first,len(order)].astype("u4"),
        row=np.r_[0,np.cumsum(np.bincount(br,minlength=nd//3))].astype("u4"),
        col=bc.astype("u4"),matrixIndices=scatter,rhsIndices=np.arange(cutoff,len(unique),dtype="u4"))


def copy_field(data, coll, field, offset, count, load):
    slot = coll.find(field)
    if slot is None:
        return
    a = view(slot)
    values = data[offset:offset+count]
    if load:
        values[:] = a.reshape(values.shape)
    else:
        a[:] = values.reshape(a.shape)


class Solver:
    kinds = ("PT","EE","PE","PP")

    def __init__(self, visitor, dispatch, partition, host_newton):
        self.visitor = visitor
        self.dispatch, self.surface_factory, linear, self.step_factory = dispatch
        self.host_newton=host_newton
        self.resident=None
        cfg = visitor.config()
        self.dt = scalar(cfg, "dt")
        self.gravity = attr(cfg, "gravity").reshape(3)
        self.eps = self.dt*scalar(cfg,"contact/eps_velocity")
        entries = [(s.geometry(),r.geometry()) for s,r in zip(visitor.geometries(),visitor.rest_geometries())]
        cloth = [(g,r) for g,r in entries if scalar(g.meta(),"constitution_uid")==819]
        bodies = [g for g,r in entries if scalar(g.meta(),"constitution_uid")==1]
        if len(cloth)!=1 or len(bodies)+1!=len(entries):
            raise ValueError("Metal engine requires one strain-limiting shell and affine colliders")
        self.cloth, rest = cloth[0]
        self.bodies = bodies
        c = self.cloth
        self.x = attr(c.vertices(),"position").reshape(-1,3).copy()
        self.v = attr(c.vertices(),"velocity",np.zeros_like(self.x)).reshape(-1,3).copy()
        x0 = attr(rest.vertices(),"position").reshape(-1,3)
        density = attr(c.vertices(),"mass_density")
        if density is None:
            density = scalar(c.meta(),"mass_density")
        self.mass = attr(c.vertices(),"volume").ravel()*np.asarray(density).reshape(-1)
        self.tri = attr(c.triangles(),"topo").reshape(-1,3)
        edges = attr(c.edges(),"topo").reshape(-1,2)
        self.layout=mas_layout(partition(c),edges,len(bodies))
        self.solve=linear(*self.layout) if host_newton else None
        self.fixed = attr(c.vertices(),"is_fixed").ravel().astype(bool)
        p = x0[self.tri]
        ds = (p[:,1:]-p[:,:1])
        n = np.cross(ds[:,0],ds[:,1])
        self.area = 0.5*np.linalg.norm(n,axis=1)
        n = n/(2*self.area[:,None])
        cross = np.cross(n,[0,0,1])
        rotated = ds + np.cross(cross[:,None],ds)
        denom = 1+n[:,2]
        rotated += np.cross(cross[:,None],np.cross(cross[:,None],ds))/np.where(denom==0,1,denom)[:,None,None]
        rotated[denom==0,:,:2] *= -1
        self.inv = np.linalg.inv(rotated[:,:,:2].transpose(0,2,1)).transpose(0,2,1).reshape(-1,4)
        self.ka = attr(c.triangles(),"lambda").ravel()
        self.kb = attr(c.triangles(),"stretch_stiffness_b",self.ka).ravel()
        self.mu = attr(c.triangles(),"mu").ravel()
        self.rate = attr(c.triangles(),"strain_rate",np.full(len(self.tri),100.)).ravel()
        self.hinge, self.angle, factor, keep = hinges(self.tri,edges,x0)
        self.bend = factor * attr(c.edges(),"bending_stiffness").ravel()[keep]*self.dt**2
        self.q = dofs(np.stack([attr(g.instances(),"transform")[0] for g in bodies]))
        self.qv = dofs(np.stack([attr(g.instances(),"velocity")[0] for g in bodies]))
        self.fixed_q = np.array([scalar(g.instances(),"is_fixed") for g in bodies],bool)
        self.dynamic_q = np.array([scalar(g.instances(),"is_dynamic") for g in bodies],bool)
        self.scale = np.array([scalar(g.instances(),"kappa")*scalar(g.meta(),"volume")*self.dt**2 for g in bodies])
        self.inertias = np.stack([np.r_[scalar(g.meta(),"abd_mass"),attr(g.meta(),"abd_mass_x_bar").ravel(),
                                         attr(g.meta(),"abd_mass_x_bar_x_bar").ravel()] for g in bodies])
        self.local = [attr(g.vertices(),"position").reshape(-1,3).copy() for g in bodies]
        self.offset = sum(map(len,self.local))
        self.size = self.offset+len(self.x)
        self.J = self.jacobian()
        self.free = np.r_[np.repeat(~self.fixed_q,12),np.repeat(~self.fixed,3)]
        self.rest = np.concatenate([*self.local,x0])
        self.init_surface(cfg)
        self.gradients = {}

    def jacobian(self):
        rows,cols,vals=[],[],[]
        off=0
        for i,p in enumerate(self.local):
            for axis in range(3):
                r=3*(off+np.arange(len(p)))+axis
                for j,d in enumerate([np.ones(len(p)),*p.T]):
                    rows.extend(r)
                    cols.extend([12*i+(axis if j==0 else 3+3*axis+j-1)]*len(p))
                    vals.extend(d)
            off+=len(p)
        body = sparse.coo_matrix((vals,(rows,cols)),shape=(3*off,12*len(self.q))).tocsr()
        return sparse.block_diag((body,sparse.eye(self.x.size)),format="csr")

    def init_surface(self,cfg):
        points,edges,tri,cids,bids,thickness,dhat=[],[],[],[],[],[],[]
        offset=0
        for i,g in enumerate([*self.bodies,self.cloth]):
            n=g.vertices().size()
            index_attr(g.meta(),"global_vertex_offset",offset)
            index_attr(g.meta(),"backend_abd_body_offset" if i<len(self.q) else "backend_fem_vertex_offset",i if i<len(self.q) else 0)
            points.extend(offset+np.flatnonzero(attr(g.vertices(),"is_surf").ravel()))
            for coll,topo,k in [(g.edges(),edges,2),(g.triangles(),tri,3)]:
                ids=attr(coll,"topo").reshape(-1,k)
                topo.extend(offset+ids[attr(coll,"is_surf").ravel()!=0])
            cids.extend([scalar(g.meta(),"contact_element_id")]*n)
            bids.extend([i]*n)
            thickness.extend(attr(g.vertices(),"thickness",np.zeros(n)).ravel())
            dhat.extend([scalar(g.meta(),"d_hat",scalar(cfg,"contact/d_hat"))]*n)
            offset+=n
        self.points=np.array(points,"i4")[:,None]
        self.edges=np.array(edges,"i4")
        self.triangles=np.array(tri,"i4")
        self.cid,self.bid=np.array(cids),np.array(bids)
        self.th,self.dh=np.array(thickness),np.array(dhat)
        self.self_allowed=np.array([scalar(g.meta(),"self_collision",1) for g in [*self.bodies,self.cloth]],bool)
        tab=self.visitor.contact_tabular()
        self.table=np.empty((tab.element_count(),tab.element_count(),3))
        for i,j in np.ndindex(self.table.shape[:2]):
            m=tab.at(i,j)
            self.table[i,j]=m.resistance(),m.friction_rate(),m.is_enabled()

        def leaves(ids,edges=False):
            center=self.rest[ids].mean(axis=1)
            grid=(1023*(center-center.min(axis=0))/np.maximum(np.ptp(center,axis=0),1e-20)).astype("u4")
            morton=np.zeros(len(ids),"u4")
            for bit in range(10):
                for axis in range(3):
                    morton|=((grid[:,axis]>>bit)&1)<<(3*bit+axis)
            order=np.argsort(morton,kind="stable")
            packed=np.zeros((len(ids),4),"u4")
            packed[:,:ids.shape[1]]=ids[order]
            ranks=np.arange(len(ids),dtype="u4")
            if edges:
                # Have short cloth edges query long box edges. This spreads the
                # cross-body narrow phase across the cloth instead of a few lanes.
                packed[:,2]=order
                cloth=self.bid[ids[:,0]]==len(self.q)
                ranks[np.argsort(~cloth,kind="stable")]=np.arange(len(ids),dtype="u4")
            packed[:,3]=ranks[order]
            return packed
        surface_arrays=[
            self.points.astype("u4"),leaves(self.edges,edges=True),leaves(self.triangles),pair(self.rest),
            pair(np.c_[self.th,self.dh]),np.c_[self.bid,self.cid].astype("u4"),
            self.table[:,:,2].astype("u4"),self.self_allowed.astype("u4"),
            self.table[:,:,:2].astype("f4"),np.array([self.dt,self.eps/self.dt],"f4")]
        self.margin=2*self.th.max()+self.dh.max()
        names=("points","edges","triangles","rest","params","ownership","mask","self","coeff","surfaceSettings")
        self.mesh=dict(zip(names,surface_arrays))
        if self.host_newton:
            self.surface=self.surface_factory(surface_arrays,len(self.table),self.margin)

    def gpu(self,name,n,inputs,*shapes):
        data=self.dispatch(name,n,[np.ascontiguousarray(a) for a in inputs],
                           [int(np.prod(s))*4 for s in shapes])
        return [np.frombuffer(b,"f4").reshape(s) for b,s in zip(data,shapes)]

    def global_x(self,x,q):
        return np.concatenate([*(a[:3]+p@a[3:].reshape(3,3).T for p,a in zip(self.local,q)),x])

    def fem_state(self,g,load):
        i=scalar(g.meta(),"backend_fem_vertex_offset")
        for a,name in ((self.x,"position"),(self.v,"velocity")):
            copy_field(a,g.vertices(),name,i,g.vertices().size(),load)

    def abd_state(self,g,load):
        i=scalar(g.meta(),"backend_abd_body_offset")
        for q,key in ((self.q,"transform"),(self.qv,"velocity")):
            a=matrices(q,key=="velocity")
            copy_field(a,g.instances(),key,i,g.instances().size(),load)
            if load:q[:]=dofs(a)

    def retrieve(self):
        write(self.cloth.vertices(),"position",self.x)
        for g,m in zip(self.bodies,matrices(self.q)):
            write(g.instances(),"transform",m)

    def contact_gradient(self,key,g):
        if key not in self.gradients:
            g.instances().resize(0)
            return
        ids,grad=self.gradients[key]
        coll=g.instances()
        coll.resize(ids.size)
        if coll.find("i") is None:coll.create("i",0)
        if coll.find("grad") is None:coll.create("grad",np.zeros(3))
        write(coll,"i",ids)
        write(coll,"grad",grad)

    def normal_rows(self,pos,ids,mode):
        rows=np.zeros((len(ids),16))
        p=pos[ids]
        rows[:,:3*ids.shape[1]]=(p-p[:,:1]).reshape(len(ids),-1)
        split=2 if mode==1 else 1
        u,v=ids[:,0],ids[:,split]
        rows[:,12]=self.th[u]+self.th[v]
        rows[:,13]=(self.dh[u]+self.dh[v])*.5
        rows[:,14]=self.table[self.cid[u],self.cid[v],0]*self.dt**2
        if mode==1:
            r=self.rest[ids]
            rows[:,15]=.001*((r[:,1]-r[:,0])**2).sum(axis=1)*((r[:,3]-r[:,2])**2).sum(axis=1)
        return rows

    @staticmethod
    def classes(ids, kinds):
        ids=np.frombuffer(ids,"u4").reshape(-1,4)
        kinds=np.frombuffer(kinds,"u4")
        return [ids[kinds==k,:n] for k,n in enumerate((4,4,3,2))],kinds

    def lag(self):
        ids,kinds,data=self.surface(0,pair(self.prev))
        groups,kinds=self.classes(ids,kinds)
        frame=np.frombuffer(data,"f4").reshape(-1,10)
        self.frames=[(k,ids,frame[kinds==k]) for k,ids in enumerate(groups) if len(ids)]

    def material(self,x,q,linear):
        dt=self.dt
        inertia=np.zeros((len(x),32),"f4")
        inertia[:,:3]=x-self.pred
        inertia[:,3]=self.mass
        membrane=np.zeros((len(self.tri),32),"f4")
        tri=x[self.tri]
        edges=(tri[:,1:]-tri[:,:1]).reshape(-1,6)
        membrane[:,:6]=edges
        membrane[:,6:10]=self.inv
        membrane[:,10:15]=np.stack([self.ka,self.kb,self.mu,self.rate,self.area*dt**2],axis=1)
        membrane[:,15:21]=edges-membrane[:,:6]
        membrane[:,21:25]=self.inv-membrane[:,6:10]
        membrane[:,25]=2
        a,b,c,d=x[self.hinge].transpose(1,0,2)
        bending=np.zeros((len(a),32),"f4")
        bending[:,:9]=np.c_[c-b,a-b,d-b]
        bending[:,9:11]=np.c_[self.bend,self.angle]
        nb=len(q)
        affine=np.zeros((2*nb+len(self.drive),32),"f4")
        affine[:nb,:18]=pair(q[:,3:]).reshape(nb,18)
        affine[:nb,18]=self.scale
        affine[nb:2*nb,:12]=q-self.qpred
        affine[nb:2*nb,12:25]=self.inertias
        affine[nb:2*nb,25:27]=(~self.fixed_q)[:,None]
        affine[2*nb:,:12]=q[self.drive]-self.aim
        affine[2*nb:,12:25]=self.inertias[self.drive]
        affine[2*nb:,25:27]=self.strength
        modes=np.r_[np.full(nb,3),np.full(len(affine)-nb,4)].astype("u4")
        rows=np.concatenate((inertia,bending,membrane,affine))
        modes_all=np.concatenate((np.zeros(len(x),"u4"),np.ones(len(a),"u4"),np.full(len(tri),2,"u4"),modes))
        energies,=self.gpu("material_energy",len(rows),[rows,modes_all],len(rows))
        energy=energies.sum(dtype=float)
        if not linear:return energy,None,None
        gradient=self.mass[:,None]*(x-self.pred)
        h=sparse.diags(np.repeat(self.mass,3),format="csr")
        mt,=self.gpu("membrane_derivatives",len(tri),[membrane],(len(tri),63))
        np.add.at(gradient,self.tri.ravel(),mt[:,:9].reshape(-1,3))
        h+=blocks(self.tri,mt[:,9:].reshape(-1,6,3,3).astype(float),len(x))
        if len(a):
            bt,=self.gpu("bending_local",len(a),[bending[:,:9],self.hinge,np.c_[2*bending[:,9],bending[:,10]]],(len(a),102))
            np.add.at(gradient,self.hinge.ravel(),bt[:,:12].reshape(-1,3))
            bh=bt[:,12:].reshape(-1,10,3,3).swapaxes(-1,-2)
            u,v=np.triu_indices(4)
            bh=np.where((self.hinge[:,u]>self.hinge[:,v])[:,:,None,None],bh.swapaxes(-1,-2),bh)
            h+=blocks(self.hinge,bh.astype(float),len(x))
        at,=self.gpu("affine_derivatives",len(affine),[affine,modes],(len(affine),156))
        body=at[:nb].astype(float)+at[nb:2*nb]
        np.add.at(body,self.drive,at[2*nb:])
        H=sparse.block_diag([*(sparse.csr_matrix(v) for v in body[:,12:].reshape(-1,12,12)),h],format="csr")
        return energy,np.r_[body[:,:12].ravel(),gradient.ravel()],H

    def evaluate(self,x,q,linear):
        pos=self.global_x(x,q)
        ids,kind,data=self.surface(1,pair(pos))
        active,_=self.classes(ids,kind)
        contact_energy=np.frombuffer(data,"f4").sum(dtype=float)
        energy,g,h=self.material(x,q,linear)
        energy+=contact_energy
        if not linear:return energy,None,None,active,{}
        vgrad=np.zeros((len(pos),3))
        vh=sparse.csr_matrix((pos.size,pos.size))
        public={}
        for mode,ids,frame in [*((m,ids,None) for m,ids in enumerate(active)),*self.frames]:
            n=len(ids)
            if not n:continue
            arity=ids.shape[1]
            k=np.uint32(mode)
            rows=np.zeros((n,24),"f4")
            if frame is None:
                geom=self.normal_rows(pos,ids,mode)
                rows[:,:16]=geom
                operands=[pair(geom),k]
                kernel="normal"
                suffix="_refined"
                extra=[n]
            else:
                rows[:,:3*arity]=(pos[ids]-self.prev[ids]).reshape(n,-1)
                rows[:,12:22]=frame
                rows[:,22]=self.eps
                split=2 if mode==1 else 1
                rows[:,23]=self.table[self.cid[ids[:,0]],self.cid[ids[:,split]],1]
                operands=[rows,k]
                kernel="friction"
                suffix=""
                extra=[]
            force,*flags=self.gpu(kernel+"_force"+suffix,n,operands,(n,4,3),*extra)
            if flags and flags[0].view("u4").any():raise ValueError("inadmissible Newton base")
            grad=-force[:,:arity].astype(float)
            public[self.kinds[mode]+("+N" if frame is None else "+F")]=ids,grad
            np.add.at(vgrad,ids.ravel(),grad.reshape(-1,3))
            b,*_=self.gpu(kernel+"_blocks"+suffix,n,operands,(n,arity*(arity+1)//2,3,3),*extra)
            vh+=blocks(ids,b.astype(float),len(pos))
        if linear:
            g+=self.J.T@vgrad.ravel()
            h+=self.J.T@vh@self.J
        return energy,g,h,active,public

    def advance(self):
        cfg=self.visitor.config()
        q0,x0=self.q,self.x
        self.prev=self.global_x(x0,q0)
        f=attr(self.cloth.vertices(),"external_force").reshape(-1,3)
        self.pred=x0+self.v*self.dt+(self.gravity+f/self.mass[:,None])*self.dt**2
        self.qpred=q0+self.qv*self.dt
        self.qpred[self.dynamic_q,:3]+=self.gravity*self.dt**2
        self.drive=np.array([i for i,g in enumerate(self.bodies)
                            if scalar(g.instances(),"is_constrained",0)],int)
        self.strength=np.array([attr(self.bodies[i].instances(),"strength_ratio").ravel()
                                for i in self.drive]).reshape(-1,2)
        self.aim=dofs(np.stack([attr(self.bodies[i].instances(),"aim_transform")[0] for i in self.drive])) if len(self.drive) else q0[:0]
        minimum=scalar(cfg,"newton/min_iter")
        if not self.host_newton:
            return self.advance_resident(minimum)
        self.lag()
        maximum=scalar(cfg,"newton/max_iter")
        velocity_tol=scalar(cfg,"newton/velocity_tol")
        x,q=x0,q0
        total_pcg=0
        for iteration in range(1,maximum+1):
            energy,g,h,active,public=self.evaluate(x,q,True)
            if not self.free.all():
                mask=self.free.astype(float)
                h=h.multiply(mask[:,None]).multiply(mask).tocsr()+sparse.diags(1-mask)
                g=g*mask
            h.sort_indices()
            if np.any(g):
                dq,iterations=self.solve(h.indptr.astype("u4"),h.indices.astype("u4"),h.data,
                    -g,scalar(cfg,"linear_system/tol_rate"),2*len(g))
                total_pcg+=iterations
            else:
                dq=np.zeros_like(g)
            if not np.isfinite(dq).all():raise ValueError("invalid Newton direction")
            dq,dx=np.split(dq,[q.size])
            dq=dq.reshape(q.shape)
            dx=dx.reshape(x.shape)
            pos=self.global_x(x,q)
            end=self.global_x(x+dx,q+dq)
            alpha,ccd=self.surface(2,pair(end))
            if not np.isfinite(alpha) or alpha<=0:raise ValueError("nonpositive CCD cap")
            residual_ok=np.max(abs(end-pos))<=velocity_tol*self.dt and ccd>=scalar(cfg,"newton/ccd_tol")
            for trial in range(scalar(cfg,"line_search/max_iter")+1):
                nx,nq=x+alpha*dx,q+alpha*dq
                if residual_ok or self.evaluate(nx,nq,False)[0]<=energy:break
                if trial==scalar(cfg,"line_search/max_iter"):raise ValueError("line search exhausted")
                alpha*=.5
            x,q=nx,nq
            converged=residual_ok and iteration-1>=minimum
            if converged:break
        self.x,self.q=x,q
        self.v,self.qv=(x-x0)/self.dt,(q-q0)/self.dt
        self.gradients=public
        return dict(newton_iterations=iteration,linear_solver_iterations=total_pcg,converged=bool(converged))


    def init_step(self,pose,previous):
        cfg=self.visitor.config()
        nb,nv=len(self.bodies),len(self.x)
        if self.fixed.any() or any(len(p)!=8 for p in self.local):
            raise ValueError("resident Metal step requires free cloth and eight-vertex affine boxes")
        self.drive_rows=np.array([i for i,g in enumerate(self.bodies) if g.instances().find("strength_ratio") is not None],int)
        sets=[np.arange(nv)[:,None],self.hinge,self.tri,np.arange(nb)[:,None],
              np.arange(nb)[:,None],self.drive_rows[:,None]]
        lengths=np.array(list(map(len,sets)))
        self.boundaries=np.r_[0,np.cumsum(lengths)]
        self.slices=[slice(a,b) for a,b in zip(self.boundaries[:-1],self.boundaries[1:])]
        modes=np.repeat(np.arange(6,dtype="u4"),lengths)
        ids=np.zeros((len(modes),4),"u4")
        qoff=3*self.size
        xoff=qoff+12*nb
        for mode,(indices,sl) in enumerate(zip(sets,self.slices)):
            ids[sl,:indices.shape[1]]=(xoff+3*indices if mode<3 else qoff+12*indices)
        rows=self.constants=np.zeros((len(modes),32),"f4")
        inertia,bend,membrane,shape,body,drive=self.slices
        rows[inertia,3]=self.mass
        rows[bend,9:11]=np.c_[self.bend,self.angle]
        rows[membrane,6:10]=self.inv
        rows[membrane,10:15]=np.c_[self.ka,self.kb,self.mu,self.rate,self.area*self.dt**2]
        rows[membrane,21:25]=self.inv-rows[membrane,6:10]
        rows[shape,18]=self.scale
        rows[body,12:25]=self.inertias
        rows[body,25:27]=(~self.fixed_q)[:,None]
        rows[drive,12:25]=self.inertias[self.drive_rows]
        self.predicted=np.zeros((len(modes),12,2),"f4")
        layout,mapping,offsets,vertices=self.layout
        graph=material_pattern(self.tri,self.hinge,self.drive_rows,nb,nv,self.fixed_q)
        inputs=dict(**self.mesh,**graph,base=pose,previous=previous,ids=ids,modes=modes,
            kinds=np.minimum(modes,4),constants=rows,predicted=self.predicted,
            stiffness=pair(self.table[:,:,0]*self.dt**2),layout=layout,mapping=mapping,
            clusterOffsets=offsets,clusterVertices=vertices,
            trialLayout=np.array([self.size,nb,nv,12*nb,0,0],"u4"),
            body=np.r_[np.repeat(np.arange(nb),8),nb+np.arange(nv)].astype("u4"),
            local=pair(np.concatenate([*self.local,np.zeros_like(self.x)])),fixed=self.fixed_q.astype("u4"))
        self.resident=self.step_factory(inputs,len(self.table),self.margin,
            scalar(cfg,"newton/max_iter"),scalar(cfg,"line_search/max_iter"),
            self.dt*scalar(cfg,"newton/velocity_tol"),self.dt*scalar(cfg,"newton/transrate_tol"),
            scalar(cfg,"newton/ccd_tol"),scalar(cfg,"linear_system/tol_rate"))

        # Write mutable prediction and drive coefficients into their shared Metal
        # storage before submitting the next synchronous step.
        self.predicted = inputs["predicted"]
        self.constants = inputs["constants"]

    def advance_resident(self,minimum):
        x0,q0=self.x,self.q
        pose=pair(np.concatenate([self.prev.ravel(),q0.ravel(),x0.ravel()]))
        prev=pose[:self.prev.size]
        if self.resident is None:self.init_step(pose,prev)
        inertia,_,_,_,body,drive=self.slices
        self.predicted[inertia,:3]=pair(self.pred)
        self.predicted[body]=pair(self.qpred)
        self.constants[drive,25:27]=0
        if len(self.drive):
            rows=np.searchsorted(self.drive_rows,self.drive)
            self.constants[drive,25:27][rows]=self.strength
            self.predicted[drive][rows]=pair(self.aim)
        output,normal_count,inc,forces,stats=self.resident(pose,prev,self.predicted,self.constants,minimum)
        accepted=np.frombuffer(output,"f4").reshape(-1,2).astype(float).sum(axis=1)
        _,q,x=np.split(accepted,[self.prev.size,self.prev.size+q0.size])
        self.q=q.reshape(q0.shape)
        self.x=x.reshape(x0.shape)
        self.qv,self.v=(self.q-q0)/self.dt,(self.x-x0)/self.dt
        contacts=np.frombuffer(inc,"u4").reshape(-1,12)
        gradients=-np.frombuffer(forces,"f4").reshape(-1,4,3).astype(float)
        self.gradients={}
        for category,sl in (("N",slice(None,normal_count)),("F",slice(normal_count,None))):
            records=contacts[sl]
            for k,n in enumerate((4,4,3,2)):
                which=records[:,9]==k
                if which.any():
                    if (records[which,8]!=n).any():raise ValueError("invalid public contact arity")
                    self.gradients[self.kinds[k]+"+"+category]=records[which,:n],gradients[sl][which,:n]
        return stats
