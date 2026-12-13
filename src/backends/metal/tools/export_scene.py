"""Save live resident operands at selected ticks for reconstruction by the scene benchmark."""
import os
from pathlib import Path
import runpy
import numpy as np


def install(output, selected):
    load=runpy.run_path
    paths=dict(points="mesh/points",edges="mesh/edges",triangles="mesh/triangles",rest="mesh/rest",
        params="mesh/vertex_params",ownership="mesh/ownership",mask="mesh/mask",self="mesh/self",
        coeff="mesh/coeff",surfaceSettings="mesh/settings",stiffness="mesh/stiffness",row="bulk/row",
        col="bulk/col",matrixIndices="bulk/matrix",rhsIndices="bulk/rhs",termOffsets="bulk/offsets",
        terms="bulk/template",routes="bulk/routes",ids="mat_ids",modes="mat_mode",kinds="mat_types",
        layout="layout",trialLayout="geometry",body="body",local="local",fixed="fixed",mapping="mapping",
        clusterOffsets="offsets",clusterVertices="vertices")
    def wrapped(name,*args,**kw):
        module=load(name,*args,**kw)
        if Path(name).name!="cloth_engine.py":return module
        cls=module["Solver"]
        class Export(cls):
            def __init__(self,*args):
                super().__init__(*args)
                construct=self.step_factory
                def factory(data,columns,margin,maximum,trials,xtol,qtol,ccd,pcg):
                    execute=construct(data,columns,margin,maximum,trials,xtol,qtol,ccd,pcg)
                    inputs=output/"static"
                    (inputs/"mesh").mkdir(parents=True,exist_ok=True)
                    (inputs/"bulk").mkdir(exist_ok=True)
                    for k,path in paths.items():np.ascontiguousarray(data[k]).tofile(inputs/path)
                    np.float32(margin).tofile(inputs/"mesh/margin")
                    tick=0
                    def call(pose,previous,pred,constants,minimum):
                        nonlocal tick
                        tick+=1
                        if tick in selected:
                            dest=output/f"tick-{tick}"
                            dest.mkdir()
                            for key in [*paths.values(),"mesh/margin"]:
                                (dest/key).parent.mkdir(exist_ok=True)
                                os.link(inputs/key,dest/key)
                            (dest/"mesh/edge_rank_format").write_text("canonical-index-z, query-rank-w\n")
                            for key,arr in [("initial",pose),("previous",previous),("mat_pred",pred),("mat_static",constants)]:
                                arr.tofile(dest/key)
                            with (dest/"newton").open("wb") as f:
                                np.uint32([maximum,2*data["layout"][0],trials,minimum]).tofile(f)
                                np.float32([xtol,qtol,ccd,pcg]).tofile(f)
                        try:
                            result=execute(pose,previous,pred,constants,minimum)
                        except Exception:
                            # Keep the operands of a failing step for an offline replay.
                            dest=output/f"failed-tick-{tick}"
                            dest.mkdir(exist_ok=True)
                            for key in [*paths.values(),"mesh/margin"]:
                                (dest/key).parent.mkdir(exist_ok=True)
                                if not (dest/key).exists():os.link(inputs/key,dest/key)
                            for key,arr in [("initial",pose),("previous",previous),("mat_pred",pred),("mat_static",constants)]:
                                np.asarray(arr).tofile(dest/key)
                            with (dest/"newton").open("wb") as f:
                                np.uint32([maximum,2*data["layout"][0],trials,minimum]).tofile(f)
                                np.float32([xtol,qtol,ccd,pcg]).tofile(f)
                            raise
                        if tick in selected:
                            for key,b in zip(("expected_pose","expected_incidence","expected_forces"),(result[0],result[2],result[3])):
                                (dest/key).write_bytes(b)
                            np.uint32([result[1],len(result[2])//48-result[1]]).tofile(dest/"expected_counts")
                        return result
                    return call
                self.step_factory=factory
        module["Solver"]=Export
        return module
    runpy.run_path=wrapped
