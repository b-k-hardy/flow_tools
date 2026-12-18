"""Module for segmentation of MRI data."""

import networkx as nx
import numpy as np
import plotly.graph_objects as go
from scipy.interpolate import splev, splprep
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

MAX_PLANE_RADIUS = 30e-3  # [m] planes stop here so they do not cut through a neighboring vessel


def gen_orthogonal_vectors(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Generate two orthogonal vectors to the given normal vector.

    Args:
        normal (np.ndarray): Normal vector to the plane.

    Returns:
        tuple[np.ndarray, np.ndarray]: Two orthogonal vectors.

    """
    # Generate a vector that is not parallel to the normal
    not_parallel = np.array([0, 1, 0]) if np.allclose(normal, [1, 0, 0]) else np.array([1, 0, 0])

    # Use the cross product to find two orthogonal vectors
    u = np.cross(normal, not_parallel)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)

    return u, v


# NOTE: might be able to vectorize this process to find every plane at once. Will avoid slow python for loop
# Additional vectorization will first be necessary to make this function more efficient (for loop in line 67)
def find_planes(point: np.ndarray, normal: np.ndarray, max_radius: float) -> np.ndarray:
    """Generate a plane based on a point and its normal vector.

    Args:
        point (np.ndarray): Position vector of the plane center.
        normal (np.ndarray): Normal vector of the plane.
        max_radius (float): Radius in voxels that the plane has to cover.

    Returns:
        np.ndarray: Array of points in the plane.

    """
    # ensure that plane normal is actually normalized
    normal /= np.linalg.norm(normal)
    u, v = gen_orthogonal_vectors(normal)

    # sample finer than one voxel so the rounded plane has no gaps
    half_width = max(15, max_radius)
    n = int(np.ceil(half_width * 50 / 15))
    u_full = np.outer(np.linspace(-half_width, half_width, n), u)
    v_full = np.outer(np.linspace(-half_width, half_width, n), v)

    u_grid = np.zeros((n * n, 3))
    for i in range(n):
        u_grid[i * n : (i + 1) * n, :] = u_full + v_full[i, :]

    return u_grid + point


def generate_plane_volume(
    plane: np.ndarray,
    segmentation: np.ndarray,
    center_point: np.ndarray,
    max_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Take 3D plane and return the indices of the plane within the segmentation.

    In addition to returning the image indices of the plane, this function removes any points that are not
    contained within the total segmentation. There is also a maximum plane radius to prevent a single
    plane from cutting through the descending and ascending aorta simultaneously.

    Args:
        plane (np.ndarray): n_points x 3 array of points in the plane
        segmentation (np.ndarray): Binary image of the segmentation
        center_point (np.ndarray): Point on centerline where plane is generated. This serves as the center of the plane.
        max_radius (float): Maximum plane radius in voxels.

    Returns:
        tuple[np.ndarray, np.ndarray]: 3D coords of plane for plotting and the plane mask for pressure calculations

    """
    # convert to integer indices
    plane_vol_idx = np.round(plane).astype(int)
    plane_vol = np.zeros(segmentation.shape)

    # remove far away points
    plane_vol_idx = plane_vol_idx[
        np.linalg.norm(plane_vol_idx - center_point, axis=1) < max_radius,
        :,
    ]

    # fill in the plane mask
    for j in range(len(plane_vol_idx)):
        try:
            plane_vol[plane_vol_idx[j, 0], plane_vol_idx[j, 1], plane_vol_idx[j, 2]] = 1
        except IndexError:
            continue

    # intersection of segmentation mask and plane mask
    plane_vol = plane_vol * segmentation

    plane_vol_idx = np.nonzero(plane_vol)

    return np.array(plane_vol_idx).T, plane_vol


def skeleton_points_to_graph(pts_ijk: np.ndarray) -> nx.Graph:
    """Connect skeleton voxels that touch (26-connectivity), weighting edges by distance in voxels.

    Args:
        pts_ijk (np.ndarray): n_points x 3 array of skeleton voxel indices

    Returns:
        nx.Graph: graph with one node per skeleton voxel

    """
    pts = [tuple(p) for p in pts_ijk]
    S = set(pts)
    G = nx.Graph()
    for p in pts:
        G.add_node(p)
        i, j, k = p
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    if di == dj == dk == 0:
                        continue
                    q = (i + di, j + dj, k + dk)
                    if q in S:
                        w = (di * di + dj * dj + dk * dk) ** 0.5
                        G.add_edge(p, q, weight=w)
    return G


def graph_diameter_path(G: nx.Graph) -> list[tuple[int, int, int]]:
    """Find the longest shortest path through the skeleton, which leaves out any side branches.

    Only the largest connected piece of the graph is used.

    Args:
        G (nx.Graph): skeleton graph from skeleton_points_to_graph

    Returns:
        list[tuple[int, int, int]]: ordered voxel indices from one end of the vessel to the other

    """
    # double sweep using weighted shortest paths
    a = next(iter(max(nx.connected_components(G), key=len)))
    dist_a = nx.single_source_dijkstra_path_length(G, a, weight="weight")
    b = max(dist_a, key=dist_a.get)

    dist_b, paths_b = nx.single_source_dijkstra(G, b, weight="weight")
    c = max(dist_b, key=dist_b.get)

    return paths_b[c]  # ordered list of nodes from b to c


def smooth_skeletonize(segmentation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a binary segmentation to an ordered, smoothed centerline.

    The segmentation is dilated first to close the gap left by a dissection flap.

    Args:
        segmentation (np.ndarray): 3D binary segmentation array

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: skeleton image, ordered skeleton points,
        smoothed spline points, and spline derivative

    """
    segmentation_dilated = binary_dilation(segmentation, iterations=5)
    skel = skeletonize(segmentation_dilated.astype(np.uint8))  # downcast to save time
    graph = skeleton_points_to_graph(np.argwhere(skel))
    points = np.array(graph_diameter_path(graph))

    # the path can come out in either direction, so pick one; orient_against_flow has the final say
    if points[0, 0] < points[-1, 0]:
        points = points[::-1]

    tck, u = splprep([points[:, 0], points[:, 1], points[:, 2]])
    new_points = splev(u, tck)
    first_deriv = splev(u, tck, der=1)

    return skel, points, np.asarray(new_points).T, np.asarray(first_deriv).T


def orient_against_flow(
    spline_points: np.ndarray,
    spline_deriv: np.ndarray,
    flow_data: np.ndarray,
    segmentation: np.ndarray,
    dx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Make the centerline run from outlet to inlet, which is the order plane_drawer expects.

    Every voxel's velocity is projected onto the centerline direction at its closest centerline point. If the average over
    the vessel and the cardiac cycle points along the centerline, the centerline is reversed.

    Args:
        spline_points (np.ndarray): Points that make up the spline
        spline_deriv (np.ndarray): Gradient of the spline
        flow_data (np.ndarray): Velocity (component, x, y, z, t)
        segmentation (np.ndarray): 3D binary segmentation array
        dx (np.ndarray): Voxel spacing in meters

    Returns:
        tuple[np.ndarray, np.ndarray]: spline points and derivative, reversed if needed

    """
    voxels = np.argwhere(segmentation)
    _, closest = cKDTree(spline_points * dx).query(voxels * dx)
    tangents = spline_deriv / np.linalg.norm(spline_deriv, axis=1, keepdims=True)

    mean_velocity = flow_data[:, *voxels.T].mean(axis=-1).T
    if np.sum(mean_velocity * tangents[closest]) > 0:
        return spline_points[::-1], -spline_deriv[::-1]

    return spline_points, spline_deriv


def plane_drawer(
    segmentation: np.ndarray,
    spline_points: np.ndarray,
    spline_deriv: np.ndarray,
    dx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate planes and plot them with the segmentation and spline.

    TODO(Brandon): Ultimate goal is to make this function even more interactive.
    A user should be able to drag the slider to select an inlet and outlet plane.
    Currently, as a proof of concept, the function simply takes the 8th and 8th last
    planes as inlet/outlet.

    Args:
        segmentation (np.ndarray): Binary image of segmentation mask
        spline_points (np.ndarray): Points that make up the spline
        spline_deriv (np.ndarray): Gradient of the spline. Necessary for plane generation.
        dx (np.ndarray): Voxel spacing in meters, used to size the planes.

    Returns:
        tuple[np.ndarray, np.ndarray]: outlet plane mask and inlet plane mask, respectively

    """
    # set up grid for plotting
    xv = np.arange(0, segmentation.shape[0], 1)
    yv = np.arange(0, segmentation.shape[1], 1)
    zv = np.arange(0, segmentation.shape[2], 1)
    x_grid, y_grid, z_grid = np.meshgrid(xv, yv, zv, indexing="ij")

    # initialize figure
    fig = go.Figure()

    # add segmentation as volume rendering
    fig.add_trace(
        go.Volume(
            x=x_grid.flatten(),
            y=y_grid.flatten(),
            z=z_grid.flatten(),
            value=segmentation.flatten(),
            isomin=0.9,
            isomax=1.0,
            opacity=0.1,
            surface_count=1,
            showscale=False,
        ),
    )

    # add spline as scatter plot
    fig.add_trace(
        go.Scatter3d(
            x=spline_points[:, 0],
            y=spline_points[:, 1],
            z=spline_points[:, 2],
            marker={
                "size": 4,
                "colorscale": "Viridis",
            },
            line={"color": "red", "width": 2},
        ),
    )

    # add planes
    max_radius = MAX_PLANE_RADIUS / np.mean(dx)
    planes = []
    for i in range(spline_points.shape[0]):
        center_point = np.array(
            [spline_points[i, 0], spline_points[i, 1], spline_points[i, 2]],
        )

        plane = find_planes(
            np.array([spline_points[i, 0], spline_points[i, 1], spline_points[i, 2]]),
            np.array([spline_deriv[i, 0], spline_deriv[i, 1], spline_deriv[i, 2]]),
            max_radius,
        )

        plane, plane_seg = generate_plane_volume(plane, segmentation, center_point, max_radius)
        planes.append(plane_seg)

        fig.add_trace(
            go.Scatter3d(
                visible=False,
                x=plane[:, 0],
                y=plane[:, 1],
                z=plane[:, 2],
                marker={"size": 4, "color": "blue"},
            ),
        )

    # Make 12th trace visible
    fig.data[12].visible = True

    # Create and add slider
    steps = []
    for i in range(len(fig.data)):
        step = {
            "method": "update",
            "args": [
                {"visible": [False] * len(fig.data)},  # make every trace invisible first
                {"title": "Slider switched to plane: " + str(i)},
            ],
        }

        # Make the i-th trace visible and ensure that skeleton is always visible
        step["args"][0]["visible"][1] = True
        step["args"][0]["visible"][i] = True
        steps.append(step)

    sliders = [
        {
            "active": 10,
            "currentvalue": {"prefix": "Plane: "},
            "pad": {"t": 50},
            "steps": steps,
        },
    ]
    fig.update_layout(
        scene={
            "aspectmode": "data",
        },
        sliders=sliders,
        xaxis_fixedrange=True,
        yaxis_fixedrange=True,
    )

    fig.show()

    return planes[8], planes[-8]
