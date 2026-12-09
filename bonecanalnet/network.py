"""Network-level analysis of the canal system.

* graph descriptors from the skeleton graph (nodes = junctions / ends,
  edges = branches): components, loops (cyclomatic number), degree
  statistics, redundancy indices
* transcortical connectivity: components / shortest paths joining the
  endosteal (marrow) and periosteal surfaces, bottleneck radii
* Poiseuille flow model on the graph -> transcortical hydraulic conductance
  and an equivalent Darcy permeability of the cortex
* watershed pore-network extraction with PoreSpy SNOW2 (pore bodies,
  throats / constrictions, coordination numbers), exportable to OpenPNM
"""
from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve

log = logging.getLogger("bonecanalnet")


def to_networkx(br: pd.DataFrame, nd: pd.DataFrame) -> nx.MultiGraph:
    G = nx.MultiGraph()
    for r in nd.itertuples():
        G.add_node(int(r.node), kind=r.kind, pos=(r.z, r.y, r.x), radius=r.radius)
    for r in br.itertuples():
        G.add_edge(int(r.node_src), int(r.node_dst), key=int(r.branch), length=r.length, radius=r.radius,
                   orientation=r.orientation)
    return G


def graph_metrics(br: pd.DataFrame, nd: pd.DataFrame, ct_tv: float, ps_area: float, ec_area: float,
                  ct_th: float, cfg):
    """Returns (metrics dict, component table, transcortical path table)."""
    m = {}
    if len(br) == 0:
        return {"N.branches": 0}, pd.DataFrame(), pd.DataFrame()
    ids = nd.node.values
    index = {n: i for i, n in enumerate(ids)}
    u = br.node_src.map(index).values
    v = br.node_dst.map(index).values
    N, E = len(ids), len(br)
    A = sparse.coo_matrix((np.ones(E), (u, v)), shape=(N, N))
    ncomp, comp = csgraph.connected_components(A, directed=False)
    br["network_component"] = comp[u]
    nd["network_component"] = comp
    kinds = nd.kind.values
    deg = nd.degree.values
    junc = kinds == "junction"
    L = br.length.values
    m.update({
        "N.branches": int(E), "N.nodes": int(N), "N.junctions": int(junc.sum()),
        "N.ends_blind": int((kinds == "end_blind").sum()),
        "N.openings_periosteal": int((kinds == "end_periosteal").sum()),
        "N.openings_endosteal": int((kinds == "end_endosteal").sum()),
        "N.network_components": int(ncomp),
        "N.loops": int(E - N + ncomp),
        "Po.Le_total": float(L.sum()),
        "Po.Le_density": float(L.sum() / ct_tv),             # pore-network length per tissue volume
        "N.branches/Ti.V": E / ct_tv, "N.junctions/Ti.V": float(junc.sum() / ct_tv),
        "Conn.D_graph": (E - N + ncomp) / ct_tv,
        "junction_degree_mean": float(deg[junc].mean()) if junc.any() else np.nan,
        "loops_per_junction": float((E - N + ncomp) / max(junc.sum(), 1)),
        "beta_index": E / N,                                 # edges per node
        "gamma_index": E / max(3 * (N - 2), 1),              # realised / possible links
        "openings_periosteal_per_area": float((kinds == "end_periosteal").sum() / max(ps_area, 1e-12)),
        "openings_endosteal_per_area": float((kinds == "end_endosteal").sum() / max(ec_area, 1e-12))
        if ec_area > 0 else np.nan,
    })
    for t in ("isolated", "terminal", "link", "cycle"):
        m[f"N.branches_{t}"] = int((br.type == t).sum())
    # ---- per-component table
    g = br.groupby("network_component")
    wd = (br.diameter * br.length).groupby(br.network_component).sum()
    ct = pd.DataFrame({"bone": br.bone.iloc[0], "n_branches": g.size(), "length": g.length.sum(),
                       "volume": g.volume.sum()})
    ct["diameter_mean"] = wd / ct.length.clip(lower=1e-12)
    kc = pd.crosstab(nd.network_component, nd.kind)
    ct["n_nodes"] = nd.groupby("network_component").size()
    for col, key in (("n_junctions", "junction"), ("n_periosteal", "end_periosteal"), ("n_endosteal", "end_endosteal")):
        ct[col] = kc[key].reindex(ct.index).fillna(0).astype(int) if key in kc else 0
    ct["n_loops"] = ct.n_branches - ct.n_nodes + 1
    ct["transcortical"] = (ct.n_periosteal > 0) & (ct.n_endosteal > 0)
    ct["closed"] = (ct.n_periosteal == 0) & (ct.n_endosteal == 0)
    ct = ct.reset_index()
    m["N.transcortical_components"] = int(ct.transcortical.sum())
    m["N.closed_components"] = int(ct.closed.sum())
    m["largest_component_length_fraction"] = float(ct.length.max() / L.sum())
    m["transcortical_length_fraction"] = float(ct.length[ct.transcortical].sum() / L.sum())

    # ---- shortest transcortical paths (periosteal opening -> nearest endosteal opening)
    peri = np.nonzero(kinds == "end_periosteal")[0]
    endo = np.nonzero(kinds == "end_endosteal")[0]
    paths = []
    if len(peri) and len(endo):
        # keep the shortest of parallel edges
        e = pd.DataFrame({"u": np.minimum(u, v), "v": np.maximum(u, v), "w": L, "b": br.branch.values,
                          "rmin": br.radius_min.values})
        e = e[e.u != e.v].sort_values("w").drop_duplicates(["u", "v"])
        W = sparse.coo_matrix((e.w, (e.u, e.v)), shape=(N + 1, N + 1)).tolil()
        for s in endo:           # virtual super source
            W[N, s] = 1e-9
        W = W.tocsr()
        dist, pred = csgraph.dijkstra(W, directed=False, indices=N, return_predecessors=True)
        rmin_of = {(a, b): r for a, b, r in zip(e.u, e.v, e.rmin)}
        xyz = nd[["z", "y", "x"]].values
        for p in peri:
            if not np.isfinite(dist[p]):
                continue
            node, bott, hops = p, np.inf, 0
            while pred[node] != N and pred[node] >= 0:
                q = pred[node]
                bott = min(bott, rmin_of[(min(node, q), max(node, q))])
                node, hops = q, hops + 1
            straight = float(np.linalg.norm(xyz[p] - xyz[node]))
            paths.append({"bone": br.bone.iloc[0], "node_periosteal": int(ids[p]), "node_endosteal": int(ids[node]),
                          "path_length": float(dist[p]), "straight_distance": straight,
                          "path_tortuosity": float(dist[p] / max(straight, 1e-9)),
                          "bottleneck_radius": float(bott), "n_branches": hops})
    paths = pd.DataFrame(paths)
    m["N.transcortical_paths"] = int(len(paths))
    if len(paths):
        m["transcortical_path_length_median"] = float(paths.path_length.median())
        m["transcortical_path_tortuosity_median"] = float(paths.path_tortuosity.median())
        m["transcortical_bottleneck_radius_median"] = float(paths.bottleneck_radius.median())

    # ---- Poiseuille network model: unit pressure drop endosteum -> periosteum
    m.update(hydraulic_conductance(br, u, v, peri, endo, N, ps_area, ct_th, cfg))
    return m, ct, paths


def hydraulic_conductance(br, u, v, peri, endo, N, ps_area, ct_th, cfg):
    """Total flow for a unit pressure difference between all endosteal and all
    periosteal openings (laminar Poiseuille flow in every branch, radius
    varying along the branch: R = 8 mu / pi * integral dl / r^4)."""
    out = {"hydraulic_conductance": 0.0, "permeability_equivalent": 0.0}
    if len(peri) == 0 or len(endo) == 0:
        return out
    mu = cfg.flow_viscosity
    g = np.pi / (8.0 * mu) / br.resistance_geom.values          # unit^3 / (Pa s)
    ok = u != v
    G = sparse.coo_matrix((np.r_[g[ok], g[ok]], (np.r_[u[ok], v[ok]], np.r_[v[ok], u[ok]])), shape=(N, N)).tocsr()
    Lap = sparse.diags(np.asarray(G.sum(1)).ravel()) - G
    p = np.full(N, np.nan)
    p[endo], p[peri] = 1.0, 0.0
    # only nodes in components that touch both boundaries carry flow
    nc, lab = csgraph.connected_components(G, directed=False)
    good = np.intersect1d(lab[endo], lab[peri])
    free = np.isnan(p) & np.isin(lab, good)
    fixed = ~np.isnan(p)
    if free.any():
        A = Lap[free][:, free].tocsc() + sparse.eye(int(free.sum())) * 1e-30
        b = -Lap[free][:, fixed] @ p[fixed]
        p[free] = spsolve(A, b)
    p = np.nan_to_num(p, nan=0.0)
    q = Lap @ p
    Q = float(q[endo][np.isin(lab[endo], good)].sum())            # flow leaving the endosteal nodes
    out["hydraulic_conductance"] = Q                              # unit^3 / (Pa s) for dP = 1
    if ps_area > 0 and ct_th and np.isfinite(ct_th):
        out["permeability_equivalent"] = Q * mu * ct_th / ps_area  # Darcy k [unit^2]
    return out


# ------------------------------------------------------------------- PoreSpy SNOW2
def snow_network(canal: np.ndarray, roi, cfg):
    """Watershed-based pore-network extraction (Gostick 2017, PoreSpy ``snow2``).

    Complements the skeleton graph: the canal space is partitioned into pore
    bodies separated at constrictions (throats).  Returns (metrics, pore table,
    throat table, openpnm-style network dict)."""
    import porespy as ps
    ps.settings.tqdm["disable"] = True
    pos = [np.nonzero(canal.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    if len(pos[0]) == 0:
        return {}, pd.DataFrame(), pd.DataFrame(), None
    sl = tuple(slice(max(p.min() - 2, 0), p.max() + 3) for p in pos)
    sub = canal[sl]
    vs = cfg.voxel_size
    k = 1
    fixed = getattr(cfg, "snow_downsample", "auto")
    if not isinstance(fixed, str) and fixed is not None:
        k = max(int(fixed), 1)                        # the same grid for every bone and specimen: results are comparable
    elif sub.size > cfg.snow_max_voxels:
        # SNOW2 needs several label / distance volumes: run it on a down-sampled
        # copy (block majority) so that it fits; sizes stay in physical units
        k = int(np.ceil((sub.size / cfg.snow_max_voxels) ** (1 / 3)))
    if k > 1:
        shp = [n // k for n in sub.shape]
        sub = sub[:shp[0] * k, :shp[1] * k, :shp[2] * k].reshape(shp[0], k, shp[1], k, shp[2], k) \
            .mean(axis=(1, 3, 5), dtype=np.float32) >= 0.5
        log.info("SNOW2 for %s on a x%d down-sampled pore mask (%s voxels)", roi.name, k, "x".join(map(str, shp)))
    res = ps.networks.snow2(sub.astype(np.int8), voxel_size=vs * k, boundary_width=0, r_max=cfg.snow_r_max,
                            sigma=cfg.snow_sigma, accuracy="standard")
    net = res.network
    off = np.array([s.start + a.start for s, a in zip(roi.bbox, sl)], float) * vs
    conns = net["throat.conns"]
    npore = len(net["pore.coords"])
    coord = np.bincount(conns.ravel(), minlength=npore) if len(conns) else np.zeros(npore, int)
    pores = pd.DataFrame({
        "bone": roi.name, "pore": np.arange(npore),
        "z": net["pore.coords"][:, 0] + off[0], "y": net["pore.coords"][:, 1] + off[1],
        "x": net["pore.coords"][:, 2] + off[2],
        "inscribed_diameter": net["pore.inscribed_diameter"],
        "equivalent_diameter": net["pore.equivalent_diameter"],
        "volume": net["pore.volume"], "surface_area": net["pore.surface_area"], "coordination": coord})
    throats = pd.DataFrame({
        "bone": roi.name, "pore_a": conns[:, 0], "pore_b": conns[:, 1],
        "inscribed_diameter": net["throat.inscribed_diameter"],
        "equivalent_diameter": net["throat.equivalent_diameter"],
        "length": net["throat.total_length"], "direct_length": net["throat.direct_length"],
        "cross_sectional_area": net["throat.cross_sectional_area"]}) if len(conns) else pd.DataFrame()
    m = {"snow_N.pores": int(npore), "snow_N.throats": int(len(conns)), "snow_downsample": k,
         "snow_coordination_mean": float(coord.mean()) if npore else np.nan,
         "snow_pore_diameter_mean": float(pores.inscribed_diameter.mean()) if npore else np.nan}
    if len(throats):
        dmin = np.minimum(pores.inscribed_diameter.values[conns[:, 0]], pores.inscribed_diameter.values[conns[:, 1]])
        throats["constriction_ratio"] = throats.inscribed_diameter.values / np.maximum(dmin, 1e-9)
        m["snow_throat_diameter_mean"] = float(throats.inscribed_diameter.mean())
        m["snow_constriction_ratio_mean"] = float(throats.constriction_ratio.mean())
    return m, pores, throats, net
