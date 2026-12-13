"""Synthetic cloth scene for the Metal backend gate and benchmark.

A 41 x 41 strain-limiting cloth sheet rests on a fixed box. Two driven boxes press it
down, slide it sideways and rise. The scene uses only the constitutions the
Metal engine supports: StrainLimitingBaraffWitkinShell, DiscreteShellBending and
FiniteElementExternalForce on the cloth, AffineBodyConstitution and
SoftTransformConstraint on eight-vertex boxes, and IPC contact with friction.

    scene.py <out-dir> [--ticks N] [--export] [--backend metal]

Writes <out-dir>/ticks.jsonl with per-tick solver counts and the SHA-256 of the
public outputs (cloth positions, body transforms, per-type contact gradients). With
--export it also writes <out-dir>/frames/tick-<k>: the resident step's inputs and
expected outputs for the batch replay tools.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from uipc import Engine, Matrix4x4, Scene, World, builtin, view
from uipc.constitution import (AffineBodyConstitution, DiscreteShellBending, ElasticModuli2D,
                               FiniteElementExternalForce, SoftTransformConstraint,
                               StrainLimitingBaraffWitkinShell)
from uipc.core import ContactSystemFeature
from uipc.geometry import (Geometry, flip_inward_triangles, label_surface, label_triangle_orient,
                           tetmesh, trimesh)

RES = 41            # cloth vertices per side
SIZE = 0.5          # cloth side, m
CLOTH_Y = 0.004     # initial cloth height above the support, m
DRIVER = (0.08, 0.02, 0.08)  # driven box size, m
START_Z = 0.12      # driven boxes start at z = +-START_Z
SLIDE_X = 0.06      # and both slide by +SLIDE_X along x
TOP_Y = 0.03        # driven box bottom face before pressing
PRESS_Y = 0.0035    # driven box bottom face aim while pressing
DOWN, SLIDE, HOLD, UP = 20, 40, 10, 20  # ticks per phase
KINDS = ("PT", "EE", "PE", "PP")


def sheet():
    s = np.linspace(-SIZE / 2, SIZE / 2, RES)
    x, z = np.meshgrid(s, s)
    v = np.c_[x.ravel(), np.full(x.size, CLOTH_Y), z.ravel()]
    f = []
    for j in range(RES - 1):
        for i in range(RES - 1):
            a = j * RES + i
            f += [[a, a + 1, a + RES + 1], [a, a + RES + 1, a + RES]]
    m = trimesh(v, np.array(f, np.int32))
    label_surface(m)
    return m


def box(half):
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half
    t = np.array([[0, 2, 1, 4], [3, 1, 2, 7], [5, 4, 1, 7], [6, 2, 4, 7], [1, 4, 2, 7]], np.int32)  # positive volumes
    m = tetmesh(c, t)
    label_surface(m)
    label_triangle_orient(m)
    return flip_inward_triangles(m)


def transform(x, y, z):
    t = Matrix4x4.Identity()
    t[0:3, 3] = [x, y, z]
    return t


def driver_pose(tick, side):
    """Aim centre of one driven box at animator frame `tick`, piecewise linear."""
    h = DRIVER[1] / 2
    z = side * START_Z
    if tick < DOWN:
        return 0.0, TOP_Y + h + tick / DOWN * (PRESS_Y - TOP_Y), z
    tick -= DOWN
    if tick < SLIDE:
        return tick / SLIDE * SLIDE_X, PRESS_Y + h, z
    tick -= SLIDE
    if tick < HOLD:
        return SLIDE_X, PRESS_Y + h, z
    a = min((tick - HOLD) / UP, 1.0)
    return SLIDE_X, PRESS_Y + h + a * (TOP_Y - PRESS_Y), z


def build(engine):
    config = Scene.default_config()
    config["dt"] = 0.004
    config["gravity"] = [[0.0], [-9.8], [0.0]]
    config["contact"]["enable"] = True
    config["contact"]["friction"]["enable"] = True
    config["contact"]["d_hat"] = 0.002
    config["newton"]["max_iter"] = 200
    config["newton"]["min_iter"] = 4
    config["newton"]["velocity_tol"] = 0.01
    config["newton"]["transrate_tol"] = 0.1
    config["newton"]["ccd_tol"] = 1.0
    config["line_search"]["max_iter"] = 8
    config["linear_system"]["tol_rate"] = 1e-3
    scene = Scene(config)

    tab = scene.contact_tabular()
    tab.default_model(0.5, 1e9)
    cloth_e, box_e = tab.create("cloth"), tab.create("box")
    tab.insert(cloth_e, cloth_e, 0.3, 1e9)
    tab.insert(cloth_e, box_e, 0.5, 1e9)
    tab.insert(box_e, box_e, 0.0, 1e9, False)

    cloth = sheet()
    StrainLimitingBaraffWitkinShell().apply_to(cloth, ElasticModuli2D.youngs_poisson(1e6, 0.3),
                                               ElasticModuli2D.youngs_poisson(1e5, 0.3),
                                               200.0, 0.001, 100.0)
    DiscreteShellBending().apply_to(cloth, 1e-4)
    FiniteElementExternalForce().apply_to(cloth, np.zeros(3))
    cloth_e.apply_to(cloth)
    slots = [scene.objects().create("cloth").geometries().create(cloth)[0]]

    abd = AffineBodyConstitution()
    support = box(np.array([0.4, 0.05, 0.4]))
    abd.apply_to(support, 1e8, 1000.0)
    box_e.apply_to(support)
    view(support.transforms())[0] = transform(0.0, -0.05, 0.0)
    view(support.instances().find(builtin.is_fixed))[:] = 1
    slots.append(scene.objects().create("support").geometries().create(support)[0])

    stc = SoftTransformConstraint()
    for side in (-1, 1):
        p = box(np.array(DRIVER) / 2)
        abd.apply_to(p, 1e8, 1000.0)
        stc.apply_to(p, np.array([100.0, 100.0]))
        box_e.apply_to(p)
        view(p.transforms())[0] = transform(*driver_pose(0, side))
        obj = scene.objects().create(f"driver{side:+d}")
        slots.append(obj.geometries().create(p)[0])

        def update(info, side=side):
            g = info.geo_slots()[0].geometry()
            view(g.instances().find(builtin.is_constrained))[0] = 1
            view(g.instances().find(builtin.aim_transform))[0] = transform(*driver_pose(info.frame(), side))

        scene.animator().insert(obj, update)
    world = World(engine)
    world.init(scene)
    return world, slots


def public_outputs(world, slots):
    """Arrays a host reads after retrieve(): cloth positions, body transforms and the
    per-vertex contact gradients of every primitive type."""
    cloth, *bodies = (s.geometry() for s in slots)
    arrays = [np.asarray(cloth.positions().view())]
    arrays += [np.asarray(b.transforms().view()) for b in bodies]
    feature = world.features().find(ContactSystemFeature)
    counts = {}
    for kind in KINDS:
        for suffix in ("+N", "+F"):
            out = Geometry()
            feature.contact_gradient(kind + suffix, out)
            counts[kind + suffix] = out.instances().size()
            for name in ("i", "grad"):
                attr = out.instances().find(name)
                arrays.append(np.asarray(attr.view()) if attr is not None else np.zeros(0))
    return arrays, counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--ticks", type=int, default=DOWN + SLIDE + HOLD + UP)
    p.add_argument("--export", action="store_true")
    p.add_argument("--backend", default="metal")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if a.export:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/backends/metal/tools"))
        from export_scene import install
        install(a.out / "frames", set(range(1, a.ticks + 1)))
    engine = Engine(a.backend, str(a.out))
    world, slots = build(engine)
    with (a.out / "ticks.jsonl").open("w") as log:
        for tick in range(1, a.ticks + 1):
            world.advance()
            world.retrieve()
            arrays, counts = public_outputs(world, slots)
            h = hashlib.sha256()
            for x in arrays:
                h.update(np.ascontiguousarray(x).tobytes())
            log.write(json.dumps(dict(tick=tick, stats=engine.frame_stats(), contacts=counts,
                                      public_sha256=h.hexdigest())) + "\n")
    print(f"ran {a.ticks} ticks into {a.out}")


if __name__ == "__main__":
    main()
