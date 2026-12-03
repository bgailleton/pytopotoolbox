"""
Basic interface to libtopotoolbox implementation of graphflood.
"""

from copy import deepcopy

import numpy as np

# pylint: disable=no-name-in-module
from . import _graphflood  # type:ignore
from . import _grid  # type:ignore
from . import _flow  # type:ignore
from . import _stream  # type:ignore
from .grid_object import GridObject

# exposing function as string dictionary
funcdict = {
    "run_full": _graphflood.graphflood_run_full,
    "run_metrics": _graphflood.graphflood_metrics,
    "sfgraph": _graphflood.graphflood_sfgraph,
    "priority_flood_TO":
    _graphflood.compute_priority_flood_plus_topological_ordering,
    "priority_flood": _graphflood.compute_priority_flood,
    "drainage_area_single_flow": _graphflood.compute_drainage_area_single_flow,
    "dynamic_graph": _graphflood.graphflood_dynamic_graph,
    "compute_input_qvol_from_area_threshold": _graphflood.compute_input_qvol_from_area_threshold,
}

__all__ = [
    "run_graphflood",
    "run_graphflood_dynamic_graph",
    "compute_input_qvol_from_area_threshold"
    ]

def run_graphflood(
    grid: GridObject,
    initial_hw: np.ndarray | GridObject | None = None,
    bcs: np.ndarray | GridObject | None = None,
    dt: float = 1e-3,
    p: float | np.ndarray | GridObject = 10 * 1e-3 / 3600,
    manning: float | np.ndarray | GridObject = 0.033,
    sfd: bool = False,
    d8: bool = True,
    n_iterations: int = 100,
    backend: str = "legacy",
    scheme: str = "explicit",
    relaxation: float = 0.02,
    warmup: int = 0,
    solver: str = "local",
):
    """
    Runs the full graphflood's algorithm as described in Gailleton et al., 2024

    Parameters
    ----------
    grid : GridObject
        A GridObject representing the digital elevation model.
    initial_hw : np.ndarray or GridObject, optional
        Flow depth.
        Default is a matrix filled with zeros and the same shape as 'grid'.
    BCs : np.ndarray or GridObject, optional
        Boundary codes.
        Default is a matrix filled with ones except for the outermost edges,
        where values are set to 3, has same shape as 'grid'
    dt : float, optional
        time step(s ~ although this is not simulated time as we make the
        steady low assumption). Default is 1e-3.
    P : float, np.ndarray, or GridObject, optional
        Precipitation rates in m.s-1
        Default is a matrix with the same shape of 'grid'
        filled with 10 * 1e-3 / 3600.
    manning : float, np.ndarray, or GridObject, optional
        Friction coefficient.
        Default is a matrix with the same shape as 'grid' filled with 0.033.
    SFD : bool, optional
        True to compute single flow directions, False to compute multiple flow
        directions. Default is `False`.
    D8 : bool, optional
        True to include diagonal paths. Default is `True`.
    N_iterations : int, optional
        Number of iterations for the simulation. Default is 100.
    backend : str, optional
        "legacy" uses the original graphflood implementation. "ttb"
        uses the flow routing of libtopotoolbox, which only supports
        multiple flow directions with D8 neighbours and no periodic
        boundaries. Default is "legacy".
    scheme : str, optional
        "explicit" updates the flow depth with the time step `dt`.
        "relax" moves the flow depth towards the Manning depth of the
        input discharge at the current water surface slope and
        ignores `dt`. It requires the "ttb" backend.
        Default is "explicit".
    relaxation : float, optional
        Fraction of the distance to the Manning depth covered at each
        iteration of the "relax" scheme. Default is 0.02.
    warmup : int, optional
        Number of iterations run before `n_iterations` by the "relax"
        scheme with a relaxation of 0.6 and depths capped at 0.5 m, to
        wet the hillslopes without overflowing the rivers. Default is 0.
    solver : str, optional
        How the "relax" scheme computes the Manning depth. "local" uses
        the slope of the current water surface. "bottom_up" solves the
        depths from the outlets upstream along the steepest receivers,
        with the slope to the depth already solved downstream.
        Default is "local".

    Returns
    -------
    GridObject
        A grid object with the computed water depths.

    Raises
    ------
    RuntimeError
        If the shape of `initial_hw`, `BCs`, `P`, or `manning` does not match
        the shape of the 'grid' GridObject`.
    ValueError
        If the backend or the scheme is unknown or does not support the
        requested options.

    Example
    -------
    .. plot::

       >>> import topotoolbox
       >>> import matplotlib.pyplot as plt
       >>> import matplotlib.colors as colors
       >>> flood = topotoolbox.run_graphflood(topotoolbox.load_dem('perfectworld'))
       >>> im = flood['hw'].plot(norm=colors.SymLogNorm(linthresh=1e-3, linscale=1))
       >>> plt.show()
    """

    # Preparing the arguments
    ny = grid.rows
    nx = grid.columns
    dx = grid.cellsize
    dim = np.array([ny, nx], dtype=np.uint64)

    # Order C for vectorised topography
    z = grid.z.ravel(order="C")

    # Ingesting the flow depth
    if initial_hw is None:
        hw = np.zeros_like(z)
    else:
        if initial_hw.shape != grid.z.shape:
            raise RuntimeError(
                """Feeding the model with initial flow depth
                requires a 2D numpy array or a GridObject of
                the same dimension of the topographic grid"""
            )

        if isinstance(initial_hw, GridObject):
            hw = initial_hw.z.ravel(order="C")
        else:
            hw = initial_hw.ravel(order="C")

    # Ingesting boundary condition
    if bcs is None:
        tbcs = np.ones((grid.rows, grid.columns), dtype=np.uint8)
        tbcs[[0, -1], :] = 3
        tbcs[:, [0, -1]] = 3
        tbcs = tbcs.ravel(order="C")
    else:
        if bcs.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with boundary conditions requires
                a 2D numpy array or a GridObject of the same dimension
                 of the topographic grid"""
            )

        if isinstance(bcs, GridObject):
            tbcs = bcs.z.ravel(order="C").astype(np.uint8)
        else:
            tbcs = bcs.ravel(order="C").astype(np.uint8)

    # Ingesting Precipitations
    if isinstance(p, np.ndarray):
        if p.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with precipitations requires a
                2D numpy array or a GridObject of the same
                dimension of the topographic grid"""
            )
        precipitations = p.ravel(order="C")
    elif isinstance(p, GridObject):
        if p.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with precipitations requires a
                2D numpy array or a GridObject of the same dimension
                of the topographic grid"""
            )
        precipitations = p.z.ravel(order="C")
    else:
        # in case precipitation is a scalar
        precipitations = np.full_like(z, p)

    # Ingesting manning
    if isinstance(manning, np.ndarray):
        if manning.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with manning requires a
                2D numpy array or a GridObject of the same dimension
                 of the topographic grid"""
            )
        manning = manning.ravel(order="C")
    elif isinstance(manning, GridObject):
        if manning.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with manning requires a
                2D numpy array or a GridObject of the same dimension
                of the topographic grid"""
            )
        manning = manning.z.ravel(order="C")
    else:
        # in case precipitation is a scalar
        manning = np.full_like(z, manning)

    tz = z.astype(np.float64)
    thw = hw.astype(np.float64)
    precipitations = precipitations.astype(np.float64)
    manning = manning.astype(np.float64)

    if scheme not in ("explicit", "relax"):
        raise ValueError(f"Scheme {scheme} is not supported")
    if solver not in ("local", "bottom_up"):
        raise ValueError(f"Solver {solver} is not supported")

    if backend == "legacy":
        if scheme != "explicit":
            raise ValueError(
                "The legacy backend only supports the explicit scheme")

        _graphflood.graphflood_run_full(
            tz, thw, tbcs, precipitations, manning,
            dim, dt, dx, sfd, d8, n_iterations, 1e-3
        )


        qvol_i = np.zeros_like(thw)
        qvol_o = np.zeros_like(thw)
        qo = np.zeros_like(thw)
        u = np.zeros_like(thw)
        sw = np.zeros_like(thw)

        _graphflood.graphflood_metrics(
            tz, thw, tbcs, precipitations, manning,
            qvol_i, qvol_o, qo, u, sw, dim, dx, d8, 1e-3 )
    elif backend == "ttb":
        if sfd or not d8:
            raise ValueError(
                "The ttb backend only supports MFD routing with D8 neighbours")

        (qvol_i, qvol_o, qo, u, sw) = _graphflood_ttb(
            tz, thw, tbcs, precipitations, manning,
            grid.shape, dt, dx, n_iterations, scheme, relaxation, warmup,
            solver)
    else:
        raise ValueError(f"Backend {backend} is not supported")


    res = {}

    resw = deepcopy(grid)
    resw.z = thw.reshape(grid.shape) #.astype(np.float32)
    res['hw'] = deepcopy(resw)
    resw.z = qvol_i.reshape(grid.shape) #.astype(np.float32)
    res['Qi'] = deepcopy(resw)
    resw.z = qvol_o.reshape(grid.shape) #.astype(np.float32)
    res['Qo'] = deepcopy(resw)
    resw.z = qo.reshape(grid.shape) #.astype(np.float32)
    res['qo'] = deepcopy(resw)
    resw.z = u.reshape(grid.shape) #.astype(np.float32)
    res['u'] = deepcopy(resw)
    resw.z = sw.reshape(grid.shape) #.astype(np.float32)
    res['Sw'] = deepcopy(resw)

    return res


def _graphflood_ttb(z, hw, bcs, precipitations, manning, shape, dt, dx,
                    n_iterations, scheme="explicit", relaxation=0.02,
                    warmup=0, solver="local", epsilon=1e-3):
    """Run graphflood with the flow routing of libtopotoolbox.

    All arrays are flattened in row-major order and hw is updated in
    place. The boundary codes are those of the legacy backend.

    Returns
    -------
    tuple of np.ndarray
        Input and output discharges, discharge per unit width, flow
        velocity and water surface slope for the final water depth.
    """
    if np.any(bcs == 9):
        raise ValueError(
            "Periodic boundaries are not supported by the ttb backend")

    nodata = bcs == 0
    outlet = np.isin(bcs, (3, 4, 5))
    inactive = nodata | outlet

    seeds = outlet.astype(np.uint8)
    receiver = np.isin(bcs, (1, 3, 4, 5, 6, 7)).astype(np.uint8).reshape(shape)
    giver = (np.isin(bcs, (1, 3, 6, 7, 8)) & ~outlet).reshape(shape)
    qvol_p = np.where(inactive, 0.0, precipitations * dx**2)

    heap = np.zeros(z.size, dtype=np.int64)
    back = np.zeros(z.size, dtype=np.int64)
    stack = np.zeros(z.size, dtype=np.int64)

    active = ~inactive
    if scheme == "explicit":
        warmup = 0

    zw = z + hw
    for i in range(warmup + n_iterations):
        (qvol_i, qvol_o, sw, width, steepest, node) = _graphflood_ttb_discharge(
            zw, z, nodata, inactive, seeds, receiver, giver, qvol_p, manning,
            shape, dx, epsilon, heap, back, stack)

        if scheme == "explicit":
            zw[active] = np.maximum(
                z[active], zw[active] + dt * (qvol_i - qvol_o)[active] / dx**2)
            continue

        # Pixels without receivers keep their depth
        (rate, cap) = (0.6, 0.5) if i < warmup else (relaxation, np.inf)
        drained = active & (steepest >= 0)
        depth = zw - z
        if solver == "bottom_up" and i >= warmup:
            target = depth.copy()
            _graphflood.graphflood_bottom_up_depth(
                target, node[::-1].copy(), steepest, width, width, z, qvol_i,
                manning)
            target = target[drained]
        else:
            target = (manning[drained] * qvol_i[drained]
                      / (width[drained] * np.sqrt(sw[drained])))**(3 / 5)
        target = np.minimum(target, cap)
        depth = depth[drained]
        zw[drained] = z[drained] + np.clip(depth + rate * (target - depth),
                                           0.0, cap)

    hw[:] = np.maximum(0.0, zw - z)

    zw = z + hw
    (qvol_i, qvol_o, sw, width, _, _) = _graphflood_ttb_discharge(
        zw, z, nodata, inactive, seeds, receiver, giver, qvol_p, manning,
        shape, dx, epsilon, heap, back, stack)

    qo = qvol_o / width
    depth = zw - z
    u = np.divide(qo, depth, out=np.zeros_like(qo), where=depth > 0)

    return (qvol_i, qvol_o, qo, u, sw)


def _graphflood_ttb_discharge(zw, z, nodata, inactive, seeds, receiver, giver,
                              qvol_p, manning, shape, dx, epsilon,
                              heap, back, stack):
    """Fill the water surface and compute the discharges of one
    graphflood iteration.

    zw is replaced by the filled water surface.

    Returns
    -------
    tuple of np.ndarray
        Input and output discharges, water surface slope, flow width,
        steepest receiver (-1 if none) and the topological order of the
        pixels, donors first.
    """
    filled = np.zeros_like(zw)
    node_count = _grid.priority_flood_f64(filled, stack, heap, back,
                                          np.where(nodata, np.nan, zw),
                                          seeds, epsilon,
                                          (shape[1], shape[0]))
    zw[~nodata] = filled[~nodata]

    filled = filled.reshape(shape)
    directions = np.zeros(shape, dtype=np.uint8)
    _flow.flow_routing_mfd_directions_f64(directions, filled)
    _flow.edgeset_mask_targets(directions, receiver)
    directions[~giver] = 0

    scan = np.zeros(shape, dtype=np.int64)
    count = _flow.edgeset_scan(scan, directions)
    weights = np.zeros(count, dtype=np.float32)
    _flow.flow_routing_mfd_weights_f64(weights, directions, filled, dx, 1e-8)

    # The reversed stack of the priority flood is a topological order
    # of the filled water surface
    node = stack[:node_count][::-1].copy()
    source = np.zeros(count, dtype=np.int64)
    target = np.zeros(count, dtype=np.int64)
    fraction = np.zeros(count, dtype=np.float32)
    count = _flow.flow_routing_edgelist(source, target, fraction, node,
                                        directions, weights, scan)
    source = source[:count]
    target = target[:count]

    qvol_i = qvol_p.copy()
    _stream.traverse_down_f64_add_mul(qvol_i,
                                      fraction[:count].astype(np.float64),
                                      source, target)

    # Manning's equation uses the steepest water surface slope and
    # the distance to the corresponding neighbour as flow width.
    # Cardinal neighbours are 1 or shape[1] pixels apart.
    offset = np.abs(source - target)
    distance = np.where((offset == 1) | (offset == shape[1]),
                        dx, np.sqrt(2) * dx)
    slope = np.maximum((zw[source] - zw[target]) / distance, 1e-8)

    sw = np.zeros_like(zw)
    idx = np.full(zw.size, -1, dtype=np.int64)
    _stream.edgelist_max_f64(sw, idx, slope, source)

    width = np.full_like(zw, dx)
    width[idx >= 0] = distance[idx[idx >= 0]]
    steepest = np.where(idx >= 0, target[idx], -1)

    depth = np.maximum(zw - z, 0.0)
    qvol_o = width / manning * depth**(5 / 3) * np.sqrt(sw)
    qvol_o[inactive] = 0.0

    return (qvol_i, qvol_o, sw, width, steepest, node)


def run_graphflood_dynamic_graph(
    grid: GridObject,
    input_qvol: np.ndarray | GridObject,
    initial_hw: np.ndarray | GridObject | None = None,
    bcs: np.ndarray | GridObject | None = None,
    dt: float = 1e-3,
    p: float | np.ndarray | GridObject = 10 * 1e-3 / 3600,
    manning: float | np.ndarray | GridObject = 0.033,
    d8: bool = True,
    n_iterations: int = 100,
):
    """
    Runs the dynamic induced graph graphflood algorithm

    Parameters
    ----------
    grid : GridObject
        A GridObject representing the digital elevation model.
    input_qvol : np.ndarray or GridObject
        Input discharge locations array [m³/s].
        Must have the same shape as 'grid'.
    initial_hw : np.ndarray or GridObject, optional
        Flow depth.
        Default is a matrix filled with zeros and the same shape as 'grid'.
    bcs : np.ndarray or GridObject, optional
        Boundary codes.
        Default is a matrix filled with ones except for the outermost edges,
        where values are set to 3, has same shape as 'grid'
    dt : float, optional
        time step (s). Default is 1e-3.
    p : float, np.ndarray, or GridObject, optional
        Precipitation rates in m.s-1
        Default is a matrix with the same shape of 'grid'
        filled with 10 * 1e-3 / 3600.
    manning : float, np.ndarray, or GridObject, optional
        Friction coefficient.
        Default is a matrix with the same shape as 'grid' filled with 0.033.
    d8 : bool, optional
        True to include diagonal paths. Default is `True`.
    n_iterations : int, optional
        Number of iterations for the simulation. Default is 100.

    Returns
    -------
    dict
        A dictionary containing GridObjects with the computed metrics:
        - 'hw': water depths
        - 'Qi': input discharge
        - 'Qo': output discharge
        - 'qo': unit discharge
        - 'u': flow velocity
        - 'Sw': wetted surface

    Raises
    ------
    RuntimeError
        If the shape of `input_qvol`, `initial_hw`, `bcs`, `p`, or `manning` does not match
        the shape of the 'grid' GridObject`.
    """

    # Preparing the arguments
    ny = grid.rows
    nx = grid.columns
    dx = grid.cellsize
    dim = np.array([ny, nx], dtype=np.uint64)

    # Order C for vectorised topography
    z = grid.z.ravel(order="C")

    # Ingesting input_qvol
    if input_qvol.shape != grid.z.shape:
        raise RuntimeError(
            """Feeding the model with input discharge requires a
            2D numpy array or a GridObject of the same dimension
            of the topographic grid"""
        )

    if isinstance(input_qvol, GridObject):
        tinput_qvol = input_qvol.z.ravel(order="C")
    else:
        tinput_qvol = input_qvol.ravel(order="C")

    # Ingesting the flow depth
    if initial_hw is None:
        hw = np.zeros_like(z)
    else:
        if initial_hw.shape != grid.z.shape:
            raise RuntimeError(
                """Feeding the model with initial flow depth
                requires a 2D numpy array or a GridObject of
                the same dimension of the topographic grid"""
            )

        if isinstance(initial_hw, GridObject):
            hw = initial_hw.z.ravel(order="C")
        else:
            hw = initial_hw.ravel(order="C")

    # Ingesting boundary condition
    if bcs is None:
        tbcs = np.ones((grid.rows, grid.columns), dtype=np.uint8)
        tbcs[[0, -1], :] = 3
        tbcs[:, [0, -1]] = 3
        tbcs = tbcs.ravel(order="C")
    else:
        if bcs.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with boundary conditions requires
                a 2D numpy array or a GridObject of the same dimension
                 of the topographic grid"""
            )

        if isinstance(bcs, GridObject):
            tbcs = bcs.z.ravel(order="C").astype(np.uint8)
        else:
            tbcs = bcs.ravel(order="C").astype(np.uint8)

    # Ingesting Precipitations
    if isinstance(p, np.ndarray):
        if p.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with precipitations requires a
                2D numpy array or a GridObject of the same
                dimension of the topographic grid"""
            )
        precipitations = p.ravel(order="C")
    elif isinstance(p, GridObject):
        if p.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with precipitations requires a
                2D numpy array or a GridObject of the same dimension
                of the topographic grid"""
            )
        precipitations = p.z.ravel(order="C")
    else:
        # in case precipitation is a scalar
        precipitations = np.full_like(z, p)

    # Ingesting manning
    if isinstance(manning, np.ndarray):
        if manning.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with manning requires a
                2D numpy array or a GridObject of the same dimension
                 of the topographic grid"""
            )
        manning = manning.ravel(order="C")
    elif isinstance(manning, GridObject):
        if manning.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with manning requires a
                2D numpy array or a GridObject of the same dimension
                of the topographic grid"""
            )
        manning = manning.z.ravel(order="C")
    else:
        # in case precipitation is a scalar
        manning = np.full_like(z, manning)

    tz = z.astype(np.float64)
    thw = hw.astype(np.float64)
    tinput_qvol = tinput_qvol.astype(np.float64)
    precipitations = precipitations.astype(np.float64)
    manning = manning.astype(np.float64)

    qwin = np.zeros_like(thw)

    _graphflood.graphflood_dynamic_graph(
        tz, thw, tbcs, precipitations, manning, tinput_qvol, qwin,
        dim, dt, dx, d8, n_iterations
    )

    qvol_i = np.zeros_like(thw)
    qvol_o = np.zeros_like(thw)
    qo = np.zeros_like(thw)
    u = np.zeros_like(thw)
    sw = np.zeros_like(thw)

    _graphflood.graphflood_metrics(
        tz, thw, tbcs, precipitations, manning,
        qvol_i, qvol_o, qo, u, sw, dim, dx, d8, 1e-3)

    res = {}

    resw = deepcopy(grid)
    resw.z = thw.reshape(grid.shape)
    res['hw'] = deepcopy(resw)
    resw.z = qwin.reshape(grid.shape)
    res['Qi'] = deepcopy(resw)
    resw.z = qvol_o.reshape(grid.shape)
    res['Qo'] = deepcopy(resw)
    resw.z = qo.reshape(grid.shape)
    res['qo'] = deepcopy(resw)
    resw.z = u.reshape(grid.shape)
    res['u'] = deepcopy(resw)
    resw.z = sw.reshape(grid.shape)
    res['Sw'] = deepcopy(resw)

    return res


def compute_input_qvol_from_area_threshold(
    grid: GridObject,
    area_threshold: float,
    hw: np.ndarray | GridObject | None = None,
    bcs: np.ndarray | GridObject | None = None,
    p: float | np.ndarray | GridObject = 10 * 1e-3 / 3600,
    d8: bool = True,
    step: float = 1e-3,
):
    """
    Compute input discharge array for dynamic graph from drainage area threshold.
    Identifies channel heads where drainage area crosses a threshold and assigns
    precipitation-weighted discharge at those entry points.

    Parameters
    ----------
    grid : GridObject
        A GridObject representing the digital elevation model.
    area_threshold : float
        Drainage area threshold for entry points [m²].
    hw : np.ndarray or GridObject, optional
        Field of water depth [m].
        Default is a matrix filled with zeros and the same shape as 'grid'.
    bcs : np.ndarray or GridObject, optional
        Boundary codes.
        Default is a matrix filled with ones except for the outermost edges,
        where values are set to 3, has same shape as 'grid'
    p : float, np.ndarray, or GridObject, optional
        Precipitation rates in m.s-1
        Default is a matrix with the same shape of 'grid'
        filled with 10 * 1e-3 / 3600.
    d8 : bool, optional
        True to include diagonal paths. Default is `True`.
    step : float, optional
        Delta_Z to apply minimum elevation increase and avoid flats during
        priority flooding. Default is 1e-3.

    Returns
    -------
    GridObject
        A grid object with the computed input discharge array [m³/s].

    Raises
    ------
    RuntimeError
        If the shape of `hw`, `bcs`, or `p` does not match
        the shape of the 'grid' GridObject`.
    """

    # Preparing the arguments
    ny = grid.rows
    nx = grid.columns
    dx = grid.cellsize
    dim = np.array([ny, nx], dtype=np.uint64)

    # Order C for vectorised topography
    z = grid.z.ravel(order="C")

    # Initialize output array
    input_qvol = np.zeros_like(z)

    # Ingesting the water depth
    if hw is None:
        thw = np.zeros_like(z)
    else:
        if hw.shape != grid.z.shape:
            raise RuntimeError(
                """Feeding the model with water depth requires a
                2D numpy array or a GridObject of the same dimension
                of the topographic grid"""
            )

        if isinstance(hw, GridObject):
            thw = hw.z.ravel(order="C")
        else:
            thw = hw.ravel(order="C")

    # Ingesting boundary condition
    if bcs is None:
        tbcs = np.ones((grid.rows, grid.columns), dtype=np.uint8)
        tbcs[[0, -1], :] = 3
        tbcs[:, [0, -1]] = 3
        tbcs = tbcs.ravel(order="C")
    else:
        if bcs.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with boundary conditions requires
                a 2D numpy array or a GridObject of the same dimension
                 of the topographic grid"""
            )

        if isinstance(bcs, GridObject):
            tbcs = bcs.z.ravel(order="C").astype(np.uint8)
        else:
            tbcs = bcs.ravel(order="C").astype(np.uint8)

    # Ingesting Precipitations
    if isinstance(p, np.ndarray):
        if p.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with precipitations requires a
                2D numpy array or a GridObject of the same
                dimension of the topographic grid"""
            )
        precipitations = p.ravel(order="C")
    elif isinstance(p, GridObject):
        if p.shape != grid.shape:
            raise RuntimeError(
                """Feeding the model with precipitations requires a
                2D numpy array or a GridObject of the same dimension
                of the topographic grid"""
            )
        precipitations = p.z.ravel(order="C")
    else:
        # in case precipitation is a scalar
        precipitations = np.full_like(z, p)

    tz = z.astype(np.float64)
    thw = thw.astype(np.float64)
    input_qvol = input_qvol.astype(np.float64)
    precipitations = precipitations.astype(np.float64)

    _graphflood.compute_input_qvol_from_area_threshold(
        input_qvol, tz, thw, tbcs, precipitations,
        area_threshold, dim, dx, d8, step
    )

    res = deepcopy(grid)
    res.z = input_qvol.reshape(grid.shape)

    return res
