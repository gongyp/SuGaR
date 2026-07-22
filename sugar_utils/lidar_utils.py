"""LiDAR point cloud preprocessing utilities for SuGaR.

Provides functions to load, align, and convert LiDAR point cloud data into
an Open3D TriangleMesh suitable for binding to SuGaR's surface.

The module supports three color initialization strategies:
  - "nearest": bake 3DGS gaussian colors via nearest-neighbor lookup
  - "renders": bake 3DGS rendered pixel colors via multi-view projection
  - "gray": neutral gray initialization (no 3DGS dependency)
"""

import os
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from typing import Optional, Union, Callable, Tuple
from warnings import warn


# ----- Point cloud loading -----

def load_lidar_pointcloud(
    lidar_path: str,
    format: str = "auto",
    remove_statistical_outliers: bool = True,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    voxel_size: Optional[float] = None,
) -> o3d.geometry.PointCloud:
    """Load a LiDAR point cloud from file.

    Supported formats: .ply, .pcd (via Open3D), .las/.laz (via laspy),
    .xyz (space-separated x y z [r g b]).

    Args:
        lidar_path: Path to the LiDAR point cloud file.
        format: File format. "auto" detects from extension.
        remove_statistical_outliers: If True, apply statistical outlier removal.
        nb_neighbors: Number of neighbors for outlier removal.
        std_ratio: Standard deviation ratio for outlier removal.
        voxel_size: If provided, downsample with voxel grid.

    Returns:
        o3d.geometry.PointCloud (no normals computed yet).
    """
    if not os.path.exists(lidar_path):
        raise FileNotFoundError(f"LiDAR point cloud not found: {lidar_path}")

    if format == "auto":
        ext = os.path.splitext(lidar_path)[1].lower()
    else:
        ext = format.lower()

    if ext in (".ply", ".pcd"):
        pcd = o3d.io.read_point_cloud(lidar_path)
    elif ext in (".las", ".laz"):
        try:
            import laspy
        except ImportError:
            raise ImportError(
                "laspy is required to load .las/.laz files. Install with: pip install laspy"
            )
        las = laspy.read(lidar_path)
        points = np.vstack((las.x, las.y, las.z)).T
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        # Try to load colors if available
        if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
            colors = np.vstack((las.red, las.green, las.blue)).T / 65535.0
            pcd.colors = o3d.utility.Vector3dVector(colors)
    elif ext in (".xyz", ".txt", ".csv"):
        data = np.loadtxt(lidar_path)
        if data.shape[1] >= 3:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(data[:, :3])
            if data.shape[1] >= 6:
                pcd.colors = o3d.utility.Vector3dVector(data[:, 3:6])
    else:
        raise ValueError(
            f"Unsupported LiDAR format: '{ext}'. "
            f"Supported formats: .ply, .pcd, .las, .laz, .xyz"
        )

    if len(pcd.points) == 0:
        raise ValueError("LiDAR point cloud is empty (0 points).")

    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)

    if remove_statistical_outliers:
        cl, ind = pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors, std_ratio=std_ratio
        )
        pcd = pcd.select_by_index(ind)

    if len(pcd.points) == 0:
        raise ValueError("LiDAR point cloud empty after outlier removal.")

    return pcd


# ----- Coordinate alignment -----

def apply_transform(
    pcd: o3d.geometry.PointCloud,
    transform: Union[np.ndarray, Callable[[np.ndarray], np.ndarray]],
    scale_factor: Optional[float] = None,
) -> o3d.geometry.PointCloud:
    """Apply a coordinate transform to align LiDAR to COLMAP/3DGS space.

    Args:
        pcd: Open3D PointCloud in LiDAR coordinate system.
        transform: Either a 4x4 homogeneous transform matrix M, where
            p_colmap = M @ p_lidar_homogeneous,
            or a callable that maps (N,3) ndarray -> (N,3) ndarray.
        scale_factor: Optional uniform scale factor applied before transform.

    Returns:
        New o3d.geometry.PointCloud in COLMAP coordinates.
    """
    points = np.asarray(pcd.points).copy()

    if scale_factor is not None:
        points = points * scale_factor

    original_points = points.copy()

    if callable(transform):
        points = transform(points)
        if not isinstance(points, np.ndarray):
            raise TypeError(
                f"Transform callable must return a numpy array, got {type(points)}"
            )
    elif isinstance(transform, np.ndarray):
        if transform.shape != (4, 4):
            raise ValueError(
                f"Transform matrix must be 4x4, got {transform.shape}"
            )
        n = points.shape[0]
        homogeneous = np.hstack([points, np.ones((n, 1))])
        points = (transform @ homogeneous.T).T[:, :3]
    else:
        raise TypeError(
            f"transform must be a 4x4 np.ndarray or callable, got {type(transform)}"
        )

    _validate_transform_output(original_points, points)

    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = o3d.utility.Vector3dVector(points)
    if pcd.has_colors():
        new_pcd.colors = pcd.colors
    if pcd.has_normals():
        new_pcd.normals = pcd.normals

    return new_pcd


def _validate_transform_output(
    original_points: np.ndarray,
    transformed_points: np.ndarray,
) -> None:
    """Validate transform output for common issues."""
    if transformed_points.shape != original_points.shape:
        raise ValueError(
            f"Transform changed point count: {original_points.shape} -> {transformed_points.shape}"
        )
    if np.any(np.isnan(transformed_points)) or np.any(np.isinf(transformed_points)):
        raise ValueError("Transform produced NaN or Inf values in output points.")

    original_bbox = np.max(original_points, axis=0) - np.min(original_points, axis=0)
    original_diag = np.linalg.norm(original_bbox)
    mean_displacement = np.linalg.norm(
        transformed_points - original_points, axis=-1
    ).mean()

    if original_diag > 1e-8 and mean_displacement > 100.0 * original_diag:
        warn(
            f"Mean displacement ({mean_displacement:.1f}) is >100x the original "
            f"bounding box diagonal ({original_diag:.1f}). "
            f"This may indicate a unit mismatch (e.g., LiDAR in mm but COLMAP in meters). "
            f"Consider applying a scale_factor."
        )


# ----- Normal estimation -----

def estimate_normals(
    pcd: o3d.geometry.PointCloud,
    knn: int = 30,
) -> o3d.geometry.PointCloud:
    """Estimate normals for a point cloud (required for Poisson reconstruction).

    Args:
        pcd: Point cloud (aligned to COLMAP space).
        knn: Number of nearest neighbors for normal estimation.

    Returns:
        Point cloud with normals (modified in place).
    """
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn)
    )
    pcd.orient_normals_consistent_tangent_plane(knn)
    return pcd


# ----- Poisson reconstruction -----

def poisson_reconstruct(
    pcd: o3d.geometry.PointCloud,
    depth: int = 10,
    vertices_density_quantile: float = 0.0,
    decimation_target: Optional[int] = None,
    clean_mesh: bool = True,
) -> o3d.geometry.TriangleMesh:
    """Perform Poisson surface reconstruction from an oriented point cloud.

    Follows the same pattern as sugar_extractors/coarse_mesh.py.

    Args:
        pcd: Oriented point cloud (with normals).
        depth: Poisson reconstruction depth. Default 10 matches SuGaR convention.
        vertices_density_quantile: If > 0, remove low-density vertices below
            this quantile.
        decimation_target: If provided, decimate mesh to this vertex count via
            quadric edge collapse.
        clean_mesh: If True, remove duplicated vertices, degenerate/duplicated
            triangles, and non-manifold edges.

    Returns:
        o3d.geometry.TriangleMesh.
    """
    if len(pcd.points) < 3:
        raise ValueError(
            f"Insufficient points for Poisson reconstruction: {len(pcd.points)}"
        )

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth
    )

    if vertices_density_quantile > 0.0:
        threshold = np.quantile(densities, vertices_density_quantile)
        vertices_to_remove = densities < threshold
        mesh.remove_vertices_by_mask(vertices_to_remove)

    if len(mesh.triangles) == 0:
        raise RuntimeError(
            "Poisson reconstruction produced an empty mesh. "
            "Try reducing depth or check input point cloud quality."
        )

    if decimation_target is not None and decimation_target > 0:
        mesh = mesh.simplify_quadric_decimation(decimation_target)

    if clean_mesh:
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_non_manifold_edges()

    # Compute vertex normals for downstream use
    mesh.compute_vertex_normals()

    return mesh


# ----- Color baking -----

def bake_colors_from_gaussians_nearest(
    mesh: o3d.geometry.TriangleMesh,
    gs_xyz: torch.Tensor,
    gs_features_dc: torch.Tensor,
    k: int = 1,
    device: str = "cuda",
) -> o3d.geometry.TriangleMesh:
    """Transfer 3DGS gaussian colors to mesh vertices via nearest-neighbor lookup.

    Args:
        mesh: Target mesh (vertices in COLMAP space).
        gs_xyz: Gaussian positions, shape (N, 3).
        gs_features_dc: Gaussian DC SH coefficients, shape (N, 1, 3) or (N, 3).
        k: Number of nearest neighbors. If k > 1, uses inverse-distance weighted
            average. Default: 1.
        device: Device for computation.

    Returns:
        Mesh with vertex_colors set (modified in place and returned).
    """
    from pytorch3d.ops import knn_points
    from sugar_utils.spherical_harmonics import SH2RGB

    verts = torch.tensor(
        np.asarray(mesh.vertices), dtype=torch.float32, device=device
    )

    if gs_xyz.device != device:
        gs_xyz = gs_xyz.to(device)
    if gs_features_dc.device != device:
        gs_features_dc = gs_features_dc.to(device)

    # Ensure correct shape for SH2RGB: (N, 3)
    if gs_features_dc.dim() == 3:
        gs_features_dc = gs_features_dc[:, 0, :]  # (N, 1, 3) -> (N, 3)

    gs_colors = SH2RGB(gs_features_dc)  # (N, 3)

    # KNN for each mesh vertex against all gaussians
    dists, idx, _ = knn_points(
        verts[None], gs_xyz[None], K=k, return_nn=False
    )
    dists = dists[0]  # (V, k)
    idx = idx[0]      # (V, k)

    if k == 1:
        baked_colors = gs_colors[idx[:, 0]]  # (V, 3)
    else:
        # Inverse-distance weighted average
        eps = 1e-10
        weights = 1.0 / (dists + eps)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        neighbor_colors = gs_colors[idx]  # (V, k, 3)
        baked_colors = (weights[..., None] * neighbor_colors).sum(dim=1)

    mesh.vertex_colors = o3d.utility.Vector3dVector(
        baked_colors.clamp(0.0, 1.0).cpu().numpy()
    )
    return mesh


def bake_colors_from_renders(
    mesh: o3d.geometry.TriangleMesh,
    gs_model,
    cameras,
    device: str = "cuda",
    camera_stride: int = 1,
    max_cameras: int = None,
    batch_size_verts: int = 20000,
) -> o3d.geometry.TriangleMesh:
    """GPU-accelerated multi-view color baking with batched vertex projection.

    Strategy:
      1. Subsample cameras (every ``camera_stride``-th view) for efficiency.
      2. Batch-project ALL mesh vertices into ALL selected cameras in one GPU
         operation to get a (C, V) visibility mask (frustum culling).
      3. Only render cameras that have at least some visible vertices.
      4. For each rendered view, use the pre-computed pixel coordinates to
         sample colors and check depth visibility on GPU.

    This avoids the "gaussians far from surface" problem of nearest-neighbor
    baking.

    Args:
        mesh: Target mesh (vertices in COLMAP space).
        gs_model: GaussianSplattingWrapper instance.
        cameras: CamerasWrapper instance (training cameras).
        device: Device for computation.
        camera_stride: Use every N-th camera (default: 8, matching eval split).
        max_cameras: Maximum number of cameras to use (default: 60).
        batch_size_verts: Vertex batch size for projection (to limit GPU memory).

    Returns:
        Mesh with vertex_colors set.
    """
    verts_np = np.asarray(mesh.vertices)
    verts = torch.tensor(verts_np, dtype=torch.float32, device=device)
    n_verts = verts.shape[0]

    # Extract vertex normals for backface culling (replaces broken depth check)
    normals_np = np.asarray(mesh.vertex_normals) if mesh.has_vertex_normals() else None
    if normals_np is not None:
        normals = torch.tensor(normals_np, dtype=torch.float32, device=device)
    else:
        normals = None
        print("  Warning: mesh has no vertex normals, backface culling disabled.")

    gs_cameras = cameras.gs_cameras

    # ---- Step 1: Subsample cameras ----
    total_cameras = len(gs_cameras)
    sampled_indices = list(range(0, total_cameras, camera_stride))
    if max_cameras is not None and len(sampled_indices) > max_cameras:
        step = max(1, len(sampled_indices) // max_cameras)
        sampled_indices = sampled_indices[::step][:max_cameras]
    n_cameras = len(sampled_indices)

    print(f"Baking colors from renders: {n_cameras} views selected "
          f"(stride={camera_stride}, total={total_cameras}).")

    # ---- Step 2: GPU-batched frustum culling ----
    # Collect camera matrices and dimensions
    proj_list = []
    w2v_list = []
    heights = []
    widths = []
    for idx in sampled_indices:
        cam = gs_cameras[idx]
        proj_list.append(cam.full_proj_transform)
        w2v_list.append(cam.world_view_transform)
        heights.append(int(cam.image_height))
        widths.append(int(cam.image_width))

    proj_all = torch.stack(proj_list)  # (C, 4, 4)
    w2v_all = torch.stack(w2v_list)    # (C, 4, 4)
    H_all = torch.tensor(heights, device=device, dtype=torch.long)
    W_all = torch.tensor(widths, device=device, dtype=torch.long)

    # Batch-project vertices to all selected cameras in chunks
    # Result: (C, V) boolean mask of which vertices project into each camera
    vis_mask_list = []  # (C, V) boolean, chunked
    px_all_list = []    # (C, V) long, pixel x
    py_all_list = []    # (C, V) long, pixel y
    z_view_list = []    # (C, V) float, view-space depth

    verts_h = torch.cat([verts, torch.ones(n_verts, 1, device=device)], dim=-1)

    for v_start in range(0, n_verts, batch_size_verts):
        v_end = min(v_start + batch_size_verts, n_verts)
        verts_chunk = verts_h[v_start:v_end]  # (B, 4)

        # Project: (C, 1, 1, 4, 4) @ (1, B, 1, 4, 1) → (C, B, 4)
        verts_clip = (proj_all[:, None] @ verts_chunk[None, :, :, None]).squeeze(-1)
        verts_view = (w2v_all[:, None] @ verts_chunk[None, :, :, None]).squeeze(-1)
        # shapes: (C, B, 4)

        # NDC coordinates: (C, B)
        ndc_x = verts_clip[..., 0] / verts_clip[..., 3].clamp(min=1e-8)
        ndc_y = verts_clip[..., 1] / verts_clip[..., 3].clamp(min=1e-8)
        z_view = verts_view[..., 2]  # (C, B)

        # Pixel coordinates: (C, B)
        px = ((ndc_x + 1.0) * 0.5 * (W_all[:, None] - 1)).long()
        py = ((1.0 - ndc_y) * 0.5 * (H_all[:, None] - 1)).long()

        # Frustum visibility: (C, B)
        vis = (
            (verts_clip[..., 3] > 0)
            & (px >= 0) & (px < W_all[:, None])
            & (py >= 0) & (py < H_all[:, None])
        )

        vis_mask_list.append(vis)
        px_all_list.append(px)
        py_all_list.append(py)
        z_view_list.append(z_view)

    # Concatenate chunks: each (C, V)
    vis_mask = torch.cat(vis_mask_list, dim=1)
    px_all = torch.cat(px_all_list, dim=1)
    py_all = torch.cat(py_all_list, dim=1)
    z_view_all = torch.cat(z_view_list, dim=1)

    del vis_mask_list, px_all_list, py_all_list, z_view_list
    torch.cuda.empty_cache()

    # ---- Step 3: Backface culling (normal-based visibility) ----
    # 3DGS renderer does NOT output per-pixel depth, so we cannot do
    # occlusion testing. Instead, we filter by vertex normal:
    # a vertex only accepts color from cameras it faces towards.
    if normals is not None:
        # Compute camera positions from world_view_transform
        cam_positions = []
        for idx in sampled_indices:
            cam = gs_cameras[idx]
            w2v = cam.world_view_transform
            R = w2v[:3, :3]
            T = w2v[3, :3]
            C_pos = -(R.T @ T)  # camera center in world space
            cam_positions.append(C_pos)
        cam_positions = torch.stack(cam_positions)  # (C, 3)

        # Compute (C, V) dot product of normals with camera-to-vertex direction
        # For each camera and vertex: dot(normal_v, C_pos_cam - vert_v)
        normal_ok_list = []
        for v_start in range(0, n_verts, batch_size_verts):
            v_end = min(v_start + batch_size_verts, n_verts)
            verts_chunk = verts[v_start:v_end]  # (B, 3)
            normals_chunk = normals[v_start:v_end]  # (B, 3)

            # cam_to_vert: (C, 1, 3) - (1, B, 3) = (C, B, 3)
            cam_to_vert = cam_positions[:, None, :] - verts_chunk[None, :, :]
            cam_to_vert = cam_to_vert / cam_to_vert.norm(dim=-1, keepdim=True).clamp(min=1e-8)

            # dot: (C, B)
            dot = (normals_chunk[None, :, :] * cam_to_vert).sum(dim=-1)
            normal_ok_list.append(dot > 0.0)  # positive dot = vertex faces camera

        normal_ok = torch.cat(normal_ok_list, dim=1)  # (C, V)
        vis_mask = vis_mask & normal_ok  # combine frustum + normal
        del normal_ok_list, normal_ok, cam_positions
        torch.cuda.empty_cache()
    else:
        print("  Normals unavailable, using frustum-only visibility.")

    # ---- Step 4: Render and sample ----
    # Note: 3DGS renderer does NOT output per-pixel depth, so occlusion
    # testing is done via normal-based backface culling (Step 3) instead.
    accum = torch.zeros(n_verts, 3, device=device)
    counts = torch.zeros(n_verts, 1, device=device)

    for i, cam_idx in enumerate(sampled_indices):
        n_vis = vis_mask[i].sum().item()
        if n_vis == 0:
            continue  # skip cameras that see nothing

        if i % 15 == 0:
            print(f"  Rendering view {i + 1}/{n_cameras} "
                  f"(cam {cam_idx}, {n_vis} visible vertices)")

        with torch.no_grad():
            render_pkg = gs_model.render_image(
                nerf_cameras=cameras,
                camera_indices=cam_idx,
                return_whole_package=True,
            )
            rendered_rgb = render_pkg["render"].detach()  # (3, H, W)

        # Visible vertices for this camera (already filtered by frustum + normal)
        cam_vis = vis_mask[i]      # (V,)
        cam_px = px_all[i]         # (V,)
        cam_py = py_all[i]         # (V,)

        vis_idx = torch.where(cam_vis)[0]
        # All frustum+normal-visible vertices: sample colors directly
        colors = rendered_rgb[:, cam_py[vis_idx], cam_px[vis_idx]].T
        accum[vis_idx] += colors
        counts[vis_idx] += 1

        # Free render buffers to avoid GPU memory accumulation
        del render_pkg, rendered_rgb
        if i % 10 == 9:
            torch.cuda.empty_cache()

    # ---- Step 4: Average and fill unseen ----
    vertex_colors = torch.zeros(n_verts, 3, device=device)
    seen = counts[:, 0] > 0
    vertex_colors[seen] = accum[seen] / counts[seen].float()

    unseen = ~seen
    if unseen.any():
        n_unseen = unseen.sum().item()
        print(f"  {n_unseen} / {n_verts} vertices invisible in all {n_cameras} views, "
              f"using nearest-neighbor interpolation.")
        if seen.any():
            from pytorch3d.ops import knn_points
            seen_verts = verts[seen]
            unseen_verts = verts[unseen]
            _, nn_idx, _ = knn_points(unseen_verts[None], seen_verts[None], K=1)
            vertex_colors[unseen] = vertex_colors[seen][nn_idx[0, :, 0]]
        else:
            vertex_colors[:] = 0.5

    vertex_colors = vertex_colors.clamp(0.0, 1.0)
    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors.detach().cpu().numpy())
    n_direct = seen.sum().item()
    print(f"Color baking complete. {n_direct} / {n_verts} vertices "
          f"({100 * n_direct / max(1, n_verts):.1f}%) have direct color samples.")
    return mesh


# ----- Fallback vertex colors -----

def ensure_vertex_colors(
    mesh: o3d.geometry.TriangleMesh,
    color: Tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> o3d.geometry.TriangleMesh:
    """Assign a default neutral color to mesh vertices if no colors exist.

    SuGaR's constructor requires vertex_colors to be present
    (sugar_model.py:230).

    Args:
        mesh: Mesh to check.
        color: Default RGB color as (r, g, b) in [0, 1].

    Returns:
        Mesh with vertex_colors set.
    """
    if not mesh.has_vertex_colors():
        n_verts = len(mesh.vertices)
        colors = np.tile(np.array(color), (n_verts, 1))
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    return mesh


# ----- Full pipeline -----

def preprocess_lidar_pipeline(
    lidar_path: str,
    transform: Union[np.ndarray, Callable],
    output_mesh_path: Optional[str] = None,
    scale_factor: Optional[float] = None,
    poisson_depth: int = 10,
    decimation_target: Optional[int] = None,
    color_init: str = "nearest",
    gs_model=None,
    cameras=None,
    device: str = "cuda",
    **kwargs,
) -> o3d.geometry.TriangleMesh:
    """Full LiDAR-to-mesh pipeline.

    Orchestrates: load -> transform -> normals -> Poisson -> color bake.

    Args:
        lidar_path: Path to LiDAR point cloud.
        transform: 4x4 matrix or callable for coordinate alignment.
        output_mesh_path: If provided, save mesh as .ply.
        scale_factor: Optional scale factor for unit conversion.
        poisson_depth: Poisson reconstruction depth.
        decimation_target: Target vertex count after decimation.
        color_init: "nearest", "renders", or "gray".
        gs_model: GaussianSplattingWrapper (required for "nearest" or "renders").
        cameras: CamerasWrapper (required for "renders").
        device: Compute device.
        **kwargs: Passed to load_lidar_pointcloud.

    Returns:
        Open3D TriangleMesh ready for SuGaR binding.
    """
    print(f"\n{'='*60}")
    print("LiDAR Preprocessing Pipeline")
    print(f"{'='*60}")

    # Step 1: Load
    print(f"\n[1/6] Loading LiDAR point cloud: {lidar_path}")
    pcd = load_lidar_pointcloud(lidar_path, **kwargs)
    print(f"  Loaded {len(pcd.points)} points.")

    # Step 2: Align
    print("\n[2/6] Applying coordinate transform...")
    pcd = apply_transform(pcd, transform, scale_factor=scale_factor)
    print("  Transform applied.")

    # Step 3: Normals
    print("\n[3/6] Estimating normals...")
    pcd = estimate_normals(pcd)
    print("  Normals computed.")

    # Step 4: Poisson reconstruction
    print("\n[4/6] Poisson surface reconstruction...")
    mesh = poisson_reconstruct(
        pcd,
        depth=poisson_depth,
        decimation_target=decimation_target,
    )
    print(f"  Reconstructed mesh: {len(mesh.vertices)} vertices, "
          f"{len(mesh.triangles)} triangles.")

    # Step 5: Color initialization
    print(f"\n[5/6] Color initialization (method: {color_init})...")
    if color_init == "nearest":
        if gs_model is None:
            raise ValueError("gs_model required for color_init='nearest'")
        gs_xyz = gs_model.gaussians.get_xyz
        gs_features = gs_model.gaussians.get_features  # (N, 1, 3)
        mesh = bake_colors_from_gaussians_nearest(
            mesh, gs_xyz, gs_features, device=device
        )
    elif color_init == "renders":
        if gs_model is None:
            raise ValueError("gs_model required for color_init='renders'")
        if cameras is None:
            raise ValueError("cameras required for color_init='renders'")
        mesh = bake_colors_from_renders(mesh, gs_model, cameras, device=device)
    elif color_init == "gray":
        mesh = ensure_vertex_colors(mesh)
    else:
        raise ValueError(f"Unknown color_init method: {color_init}")
    print(f"  Colors initialized.")

    # Step 6: Save
    print("\n[6/6] Finalizing...")
    if output_mesh_path is not None:
        os.makedirs(os.path.dirname(output_mesh_path), exist_ok=True)
        o3d.io.write_triangle_mesh(
            output_mesh_path, mesh,
            write_triangle_uvs=True,
            write_vertex_colors=True,
            write_vertex_normals=True,
        )
        print(f"  Mesh saved to: {output_mesh_path}")

    print(f"{'='*60}")
    print("Pipeline complete.")
    print(f"{'='*60}\n")
    return mesh
