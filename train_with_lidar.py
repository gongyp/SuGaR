"""Entry point for the SuGaR LiDAR pipeline.

Incorporates LiDAR-scanned point cloud as ground truth scene geometry.
The LiDAR geometry is frozen during refined training -- only gaussian
appearance (SH colors, opacities, scales, rotations) is optimized.

Pipeline:
  1. [Optional] Train vanilla 3DGS (7k iterations)
  2. Load & preprocess LiDAR point cloud
  3. Align LiDAR to COLMAP coordinate system
  4. Poisson surface reconstruction -> mesh
  5. Color initialization (nearest / renders / gray)
  6. Refined training with frozen geometry
  7. Texture extraction

Usage:
  python train_with_lidar.py \\
    -s /path/to/scene \\
    -c /path/to/3dgs_checkpoint \\
    --lidar_path /path/to/lidar.ply \\
    --lidar_transform /path/to/transform.npy
"""

import os
import argparse
import numpy as np
from sugar_utils.general_utils import str2bool
from sugar_utils.lidar_utils import preprocess_lidar_pipeline
from sugar_trainers.refine import refined_training
from sugar_extractors.refined_mesh import extract_mesh_and_texture_from_refined_sugar


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='SuGaR pipeline with LiDAR ground truth geometry.'
    )

    # ---- Required ----
    parser.add_argument('-s', '--scene_path', type=str, required=True,
                        help='Path to the COLMAP scene data (images + sparse).')
    parser.add_argument('-c', '--checkpoint_path', type=str, default=None,
                        help='Path to a pre-trained vanilla 3DGS checkpoint. '
                             'If not provided, use --train_3dgs to train one first.')
    parser.add_argument('--lidar_path', type=str, required=True,
                        help='Path to the LiDAR point cloud file (.ply, .las, .pcd, .xyz).')
    parser.add_argument('--lidar_transform', type=str, required=True,
                        help='Path to a 4x4 alignment transform matrix (.npy or .txt). '
                             'p_colmap = M @ p_lidar_homogeneous.')

    # ---- 3DGS training ----
    parser.add_argument('--train_3dgs', type=str2bool, default=False,
                        help='If True, train a vanilla 3DGS model first (7k iterations).')
    parser.add_argument('--gs_iterations', type=int, default=7_000,
                        help='Number of iterations for vanilla 3DGS training.')

    # ---- LiDAR preprocessing ----
    parser.add_argument('--poisson_depth', type=int, default=10,
                        help='Poisson reconstruction depth. Default: 10.')
    parser.add_argument('--decimation_target', type=int, default=None,
                        help='Target number of vertices after decimation. '
                             'If None, no decimation is applied.')
    parser.add_argument('--lidar_scale_factor', type=float, default=None,
                        help='Scale factor for unit conversion (e.g., 0.001 for mm->m).')
    parser.add_argument('--voxel_size', type=float, default=None,
                        help='Voxel downsampling size for LiDAR point cloud.')

    # ---- Color initialization ----
    parser.add_argument('--color_init', type=str, default='nearest',
                        choices=['nearest', 'renders', 'gray'],
                        help='Color initialization method. '
                             '"nearest": bake from 3DGS gaussians (fast). '
                             '"renders": multi-view render sampling (better quality). '
                             '"gray": neutral gray (no 3DGS needed). '
                             'Default: nearest.')
    parser.add_argument('--camera_stride', type=int, default=1,
                        help='Camera stride for renders-based color baking. '
                             'Use every N-th camera. Default: 1 (use all cameras). '
                             'Set to 8 for ~8x speedup with minimal quality loss.')
    parser.add_argument('--max_bake_cameras', type=int, default=None,
                        help='Maximum cameras for renders-based color baking. '
                             'Default: None (no limit).')

    # ---- Refined training ----
    parser.add_argument('-g', '--gaussians_per_triangle', type=int, default=6,
                        help='Number of gaussians per surface triangle. Default: 6.')
    parser.add_argument('-f', '--refinement_iterations', type=int, default=15_000,
                        help='Number of refinement iterations. Default: 15000.')
    parser.add_argument('-n', '--normal_consistency_factor', type=float, default=0.0,
                        help='Normal consistency factor (set to 0.0 when geometry is frozen). '
                             'Default: 0.0.')
    parser.add_argument('--freeze_geometry', type=str2bool, default=True,
                        help='Freeze mesh vertices during refined training. Default: True.')
    parser.add_argument('--n_vertices_in_fg', type=int, default=None,
                        help='Estimate of foreground vertex count for LR scaling. '
                             'If None, auto-computed from the LiDAR mesh.')

    # ---- Output ----
    parser.add_argument('-t', '--export_uv_textured_mesh', type=str2bool, default=True,
                        help='Export a UV-textured .obj mesh at the end. Default: True.')
    parser.add_argument('--square_size', type=int, default=8,
                        help='UV texture square size in pixels. Default: 8.')
    parser.add_argument('--export_ply', type=str2bool, default=True,
                        help='Export a .ply file with refined 3D Gaussians. Default: True.')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Base output directory. Auto-generated under ./output/lidar/ if None.')

    # ---- Bounding box ----
    parser.add_argument('-b', '--bboxmin', type=str, default=None,
                        help='Min coordinates for foreground bounding box.')
    parser.add_argument('-B', '--bboxmax', type=str, default=None,
                        help='Max coordinates for foreground bounding box.')

    # ---- Post-processing ----
    parser.add_argument('--postprocess_mesh', type=str2bool, default=False,
                        help='If True, remove border triangles with low opacity density.')
    parser.add_argument('--postprocess_density_threshold', type=float, default=0.1,
                        help='Density threshold for border triangle removal.')
    parser.add_argument('--postprocess_iterations', type=int, default=5,
                        help='Number of post-processing iterations.')

    # ---- Other ----
    parser.add_argument('--eval', type=str2bool, default=True,
                        help='Use eval split for rendering quality evaluation.')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device index.')
    parser.add_argument('--white_background', type=str2bool, default=False,
                        help='Use white background instead of black.')
    parser.add_argument('--iteration_to_load', type=int, default=7_000,
                        help='3DGS checkpoint iteration to load. Default: 7000.')

    args = parser.parse_args()

    scene_name = os.path.basename(args.scene_path.rstrip('/')) or \
                 os.path.basename(args.scene_path.rstrip('/').rstrip(os.sep))
    gpu = args.gpu

    print("=" * 60)
    print("SuGaR LiDAR Pipeline")
    print("=" * 60)
    print(f"Scene: {args.scene_path}")
    print(f"LiDAR: {args.lidar_path}")
    print(f"Transform: {args.lidar_transform}")
    print(f"Color init: {args.color_init}")
    print(f"Freeze geometry: {args.freeze_geometry}")
    print(f"Gaussians per triangle: {args.gaussians_per_triangle}")
    print(f"Refinement iterations: {args.refinement_iterations}")
    print("=" * 60)

    # ---- Stage 0: Set up output directory ----
    if args.output_dir is None:
        output_base = os.path.join('./output/lidar', scene_name)
    else:
        output_base = args.output_dir
    os.makedirs(output_base, exist_ok=True)

    # ---- Stage 1: Vanilla 3DGS training (optional) ----
    if args.train_3dgs or args.checkpoint_path is None:
        gs_output_dir = os.path.join(output_base, 'vanilla_3dgs') + os.sep
        if args.checkpoint_path is not None:
            print(f"\n[Stage 1] Using provided 3DGS checkpoint: {args.checkpoint_path}")
            gs_output_dir = args.checkpoint_path
            if not gs_output_dir.endswith(os.sep):
                gs_output_dir += os.sep
        else:
            print("\n[Stage 1] Training vanilla 3DGS (7k iterations)...")
            white_bg = '-w ' if args.white_background else ''
            os.system(
                f"CUDA_VISIBLE_DEVICES={gpu} python ./gaussian_splatting/train.py "
                f"-s {args.scene_path} "
                f"-m {gs_output_dir} "
                f"{white_bg}"
                f"--iterations {args.gs_iterations}"
            )
    else:
        gs_output_dir = args.checkpoint_path
        if not gs_output_dir.endswith(os.sep):
            gs_output_dir += os.sep
        print(f"\n[Stage 1] Using 3DGS checkpoint: {gs_output_dir}")

    # ---- Stage 2: Load transformation matrix ----
    print("\n[Stage 2] Loading alignment transform...")
    transform_path = args.lidar_transform
    if transform_path.endswith('.npy'):
        transform = np.load(transform_path)
    elif transform_path.endswith(('.txt', '.csv')):
        transform = np.loadtxt(transform_path)
    else:
        raise ValueError(
            f"Unknown transform file format: {transform_path}. "
            f"Expected .npy or .txt"
        )

    if transform.shape != (4, 4):
        raise ValueError(
            f"Transform matrix must be 4x4, got shape {transform.shape}. "
            f"Expected a homogeneous transformation matrix."
        )
    print(f"  Transform loaded: 4x4 matrix")

    # ---- Stage 3: LiDAR preprocessing (load, align, Poisson, color bake) ----
    print("\n[Stage 3] LiDAR preprocessing...")
    lidar_mesh_path = os.path.join(output_base, 'lidar_mesh.ply')

    # We need to load the 3DGS model and cameras for color baking
    # But we don't want to load the full GaussianSplattingWrapper twice
    # So we handle this in the refined_training call below

    # For now, do the pure LiDAR processing (load, align, Poisson)
    # Color baking requires the 3DGS model which will be loaded in refined_training
    from sugar_utils.lidar_utils import (
        load_lidar_pointcloud,
        apply_transform,
        estimate_normals,
        poisson_reconstruct,
        ensure_vertex_colors,
    )

    # Load and preprocess LiDAR
    print("  Loading LiDAR point cloud...")
    pcd = load_lidar_pointcloud(
        args.lidar_path,
        voxel_size=args.voxel_size,
    )
    print(f"  Loaded {len(pcd.points):,} points.")

    # Align
    print("  Applying coordinate transform...")
    pcd = apply_transform(pcd, transform, scale_factor=args.lidar_scale_factor)

    # Normals
    print("  Estimating normals...")
    pcd = estimate_normals(pcd)

    # Poisson reconstruction
    print("  Running Poisson surface reconstruction...")
    mesh = poisson_reconstruct(
        pcd,
        depth=args.poisson_depth,
        decimation_target=args.decimation_target,
    )
    print(f"  Reconstructed mesh: {len(mesh.vertices):,} vertices, "
          f"{len(mesh.triangles):,} triangles.")

    # Save the mesh first (without color bake, to be loaded by refined_training)
    os.makedirs(os.path.dirname(lidar_mesh_path), exist_ok=True)
    mesh = ensure_vertex_colors(mesh)
    import open3d as o3d
    o3d.io.write_triangle_mesh(
        lidar_mesh_path, mesh,
        write_triangle_uvs=True,
        write_vertex_colors=True,
        write_vertex_normals=True,
    )
    print(f"  Base mesh saved to: {lidar_mesh_path}")

    if args.n_vertices_in_fg is None:
        n_vertices_in_fg = len(mesh.vertices)
    else:
        n_vertices_in_fg = args.n_vertices_in_fg
    print(f"  Using n_vertices_in_fg = {n_vertices_in_fg}")

    # ---- Stage 4: Refined training with frozen geometry ----
    print(f"\n[Stage 4] Refined training (geometry FROZEN)...")

    # If color_init is 'renders', we need to bake first (requires 3DGS model)
    if args.color_init == 'renders':
        print("  Baking colors from 3DGS renders...")
        from sugar_scene.gs_model import GaussianSplattingWrapper

        nerfmodel = GaussianSplattingWrapper(
            source_path=args.scene_path,
            output_path=gs_output_dir,
            iteration_to_load=args.iteration_to_load,
            load_gt_images=False,
            eval_split=args.eval,
            eval_split_interval=8,
            white_background=args.white_background,
        )

        from sugar_utils.lidar_utils import bake_colors_from_renders
        mesh = bake_colors_from_renders(
            mesh, nerfmodel, nerfmodel.training_cameras, device=f'cuda:{gpu}',
            camera_stride=args.camera_stride,
            max_cameras=args.max_bake_cameras,
        )
        o3d.io.write_triangle_mesh(
            lidar_mesh_path, mesh,
            write_triangle_uvs=True,
            write_vertex_colors=True,
            write_vertex_normals=True,
        )
        print(f"  Mesh with baked colors saved to: {lidar_mesh_path}")
        del nerfmodel
        torch = __import__('torch')
        torch.cuda.empty_cache()

    elif args.color_init == 'nearest':
        print("  Colors will be baked from 3DGS gaussians during refined training "
              "(via SuGaR's internal initialization).")

    refined_args = AttrDict({
        'scene_path': args.scene_path,
        'checkpoint_path': gs_output_dir,
        'mesh_path': lidar_mesh_path,
        'output_dir': output_base + os.sep,
        'iteration_to_load': args.iteration_to_load,
        'normal_consistency_factor': args.normal_consistency_factor,
        'gaussians_per_triangle': args.gaussians_per_triangle,
        'n_vertices_in_fg': n_vertices_in_fg,
        'refinement_iterations': args.refinement_iterations,
        'bboxmin': args.bboxmin,
        'bboxmax': args.bboxmax,
        'export_ply': args.export_ply,
        'eval': args.eval,
        'gpu': args.gpu,
        'white_background': args.white_background,
        'freeze_geometry': args.freeze_geometry,
    })

    refined_model_path = refined_training(refined_args)
    print(f"  Refined model saved to: {refined_model_path}")

    # ---- Stage 5: Texture extraction ----
    if args.export_uv_textured_mesh:
        print(f"\n[Stage 5] Extracting textured mesh...")

        if refined_model_path is None:
            # Build path from convention
            mesh_name = os.path.basename(lidar_mesh_path).split('.')[0]
            nc_str = str(args.normal_consistency_factor).replace('.', '')
            gp_str = str(args.gaussians_per_triangle).replace('.', '')
            ckpt_dir = f'sugarfine_{mesh_name}_normalconsistency{nc_str}_gaussperface{gp_str}'
            refined_model_path = os.path.join(output_base, ckpt_dir,
                                              f'{args.refinement_iterations}.pt')

        refined_mesh_args = AttrDict({
            'scene_path': args.scene_path,
            'iteration_to_load': args.iteration_to_load,
            'checkpoint_path': gs_output_dir,
            'refined_model_path': refined_model_path,
            'mesh_output_dir': os.path.join(output_base, 'textured_mesh'),
            'sugar_mesh_path': lidar_mesh_path,
            'n_gaussians_per_surface_triangle': args.gaussians_per_triangle,
            'square_size': args.square_size,
            'eval': args.eval,
            'gpu': args.gpu,
            'postprocess_mesh': args.postprocess_mesh,
            'postprocess_density_threshold': args.postprocess_density_threshold,
            'postprocess_iterations': args.postprocess_iterations,
        })

        textured_mesh_path = extract_mesh_and_texture_from_refined_sugar(
            refined_mesh_args
        )
        print(f"  Textured mesh saved to: {textured_mesh_path}")

    print("\n" + "=" * 60)
    print("SuGaR LiDAR Pipeline Complete!")
    print(f"Output directory: {output_base}")
    print("=" * 60)
