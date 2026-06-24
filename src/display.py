from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np


def stretch01(arr: np.ndarray, p_low: float = 2, p_high: float = 98) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    lo = np.percentile(a, p_low)
    hi = np.percentile(a, p_high)
    denom = max(float(hi - lo), 1e-6)
    return np.clip((a - lo) / denom, 0.0, 1.0)


def rgb_for_display(rgb: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for i in range(3):
        out[..., i] = stretch01(rgb[..., i])
    return out


def signed_rgb_for_display(rgb: np.ndarray, clip: float = 6.0) -> np.ndarray:
    a = np.asarray(rgb, dtype=np.float32)
    clip = max(float(clip), 1e-6)
    return np.clip((a + clip) / (2.0 * clip), 0.0, 1.0)


def format_scene_timestamp(scene_name: str) -> str:
    match = re.search(r"(\d{8})", scene_name)
    if match:
        ts = match.group(1)
        return f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"
    return scene_name


def make_title(scene_name: str, stage_name: str, product: str = "RGB") -> str:
    scene_ts = format_scene_timestamp(scene_name)
    return f"{scene_ts} | {stage_name} | {product}"


def show_feature_grid(
    feature_stack: np.ndarray,
    names: list[str],
    max_cols: int = 4,
    max_items: int = 8,
    cmap: str = "viridis",
) -> None:
    n = min(feature_stack.shape[-1], max_items)
    cols = min(max_cols, n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for i in range(len(axes)):
        ax = axes[i]
        if i < n:
            img = feature_stack[..., i]
            im = ax.imshow(img, cmap=cmap)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.axis("off")
    plt.show()


def display_stage(stage: int, context: dict, scene_t1: str, scene_t2: str, scene_pair_label: str) -> None:
    if stage == 1:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        axes[0].imshow(rgb_for_display(context["t1_rgb"]))
        axes[0].set_title(make_title(scene_t1, "Stage 1", "RGB"))
        axes[0].axis("off")
        axes[1].imshow(rgb_for_display(context["t2_rgb"]))
        axes[1].set_title(make_title(scene_t2, "Stage 1", "RGB"))
        axes[1].axis("off")
        plt.show()
        return

    if stage == 2:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
        axes[0, 0].imshow(rgb_for_display(context["t1_rgb"]))
        axes[0, 0].set_title(make_title(scene_t1, "Stage 2 Input", "Original RGB"))
        axes[0, 0].axis("off")
        axes[0, 1].imshow(rgb_for_display(context["t1_intra_norm"]))
        axes[0, 1].set_title(make_title(scene_t1, "Stage 2 Output", "Homomorphic + MAD Normalized RGB"))
        axes[0, 1].axis("off")
        axes[1, 0].imshow(rgb_for_display(context["t2_rgb"]))
        axes[1, 0].set_title(make_title(scene_t2, "Stage 2 Input", "Original RGB"))
        axes[1, 0].axis("off")
        axes[1, 1].imshow(rgb_for_display(context["t2_intra_norm"]))
        axes[1, 1].set_title(make_title(scene_t2, "Stage 2 Output", "Homomorphic + MAD Normalized RGB"))
        axes[1, 1].axis("off")
        plt.show()
        return

    if stage == 3:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
        axes[0, 0].imshow(rgb_for_display(context["t1_intra_norm"]))
        axes[0, 0].set_title(make_title(scene_t1, "Stage 3 Input", "Intra-Image Normalized RGB"))
        axes[0, 0].axis("off")
        axes[0, 1].imshow(rgb_for_display(context["t1_norm"]))
        axes[0, 1].set_title(make_title(scene_t1, "Stage 3 Output", "Inter-Image Normalized RGB"))
        axes[0, 1].axis("off")
        axes[1, 0].imshow(rgb_for_display(context["t2_intra_norm"]))
        axes[1, 0].set_title(make_title(scene_t2, "Stage 3 Input", "Intra-Image Normalized RGB"))
        axes[1, 0].axis("off")
        axes[1, 1].imshow(rgb_for_display(context["t2_norm"]))
        axes[1, 1].set_title(make_title(scene_t2, "Stage 3 Output", "Inter-Image Normalized RGB"))
        axes[1, 1].axis("off")
        plt.show()
        return

    if stage == 4:
        show_feature_grid(context["pixel_features"], context["pixel_feature_names"], max_cols=4, max_items=8, cmap="magma")
        return

    if stage == 5:
        show_feature_grid(context["neighborhood_features"], context["neighborhood_feature_names"], max_cols=4, max_items=8, cmap="viridis")
        return

    if stage == 6:
        show_feature_grid(context["texture_features"], context["texture_feature_names"], max_cols=3, max_items=9, cmap="cividis")
        return

    if stage == 7:
        show_feature_grid(context["feature_stack"], context["feature_names"], max_cols=4, max_items=8, cmap="plasma")
        return

    if stage == 8:
        plt.figure(figsize=(6, 6), constrained_layout=True)
        plt.imshow(context["raw_change_mask"], cmap="gray")
        plt.title(f"{scene_pair_label} | Stage 8 | Raw Change Mask")
        plt.axis("off")
        plt.show()
        return

    if stage == 9:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        axes[0].imshow(context["clean_change_mask"], cmap="gray")
        axes[0].set_title(f"{scene_pair_label} | Stage 9 | Clean Change Mask")
        axes[0].axis("off")
        axes[1].imshow(context["component_labels"], cmap="nipy_spectral")
        axes[1].set_title(f"{scene_pair_label} | Stage 9 | Components")
        axes[1].axis("off")
        plt.show()
        return

    if stage == 10:
        features = context.get("vector_features", [])
        if features:
            fig, ax = plt.subplots(1, 1, figsize=(8, 8), constrained_layout=True)
            area_values = []
            for feat in features:
                geom = feat.get("geometry", {})
                area_values.append(float(feat.get("properties", {}).get("area_m2", 0.0)))
                if geom.get("type") == "Polygon":
                    for ring in geom.get("coordinates", []):
                        pts = np.array(ring)
                        if pts.ndim == 2 and pts.shape[1] >= 2:
                            ax.fill(pts[:, 0], pts[:, 1], alpha=0.25, color="cyan", edgecolor="black", linewidth=0.8)
                elif geom.get("type") == "MultiPolygon":
                    for poly in geom.get("coordinates", []):
                        for ring in poly:
                            pts = np.array(ring)
                            if pts.ndim == 2 and pts.shape[1] >= 2:
                                ax.fill(pts[:, 0], pts[:, 1], alpha=0.25, color="cyan", edgecolor="black", linewidth=0.8)
            ax.set_title(f"{scene_pair_label} | Stage 10 | Vector Features")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.3)
            plt.show()
            if len(area_values) > 0:
                fig, ax = plt.subplots(1, 1, figsize=(7, 4), constrained_layout=True)
                ax.hist(area_values, bins=min(20, max(5, len(area_values))), color="teal", alpha=0.85)
                ax.set_title(f"{scene_pair_label} | Stage 10 | Polygon Area Distribution")
                ax.grid(True, alpha=0.3)
                plt.show()
        else:
            print("No vector features available in context")
        return

    if stage == 11:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
        axes[0].imshow(rgb_for_display(context["t1_rgb"]))
        axes[0].set_title(make_title(scene_t1, "Stage 11", "Original RGB"))
        axes[0].axis("off")
        axes[1].imshow(rgb_for_display(context["t2_rgb"]))
        axes[1].set_title(make_title(scene_t2, "Stage 11", "Original RGB"))
        axes[1].axis("off")
        axes[2].imshow(context["clean_change_mask"], cmap="gray")
        axes[2].set_title(f"{scene_pair_label} | Stage 11 | Final Change Mask")
        axes[2].axis("off")
        plt.show()
        return

    raise ValueError(f"Unsupported stage: {stage}")
