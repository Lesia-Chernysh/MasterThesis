"""PURE decomposition built on top of existing CRP maximization caches.

PURE represents every reference sample of a source neuron by its conditional
contribution at an earlier inspection layer. Clustering those representations
partitions the source neuron into "virtual" neurons.

This module deliberately does not collect CRP results. It consumes the final
``ActMax`` or ``RelMax`` arrays owned by an existing FeatureVisualization
instance and checkpoints one artifact per source neuron.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from zennit.core import Composite

from interpretability.attribution_methods.crp.helper import load_maximization

INPUT_LAYER = "__input__"
ClusterCount = int | Literal["auto"]


def _normalise_top_neurons(
    top_neurons: Mapping[str, Mapping[int, float]],
) -> list[tuple[str, int, float]]:
    result = []
    for layer_name, neurons in top_neurons.items():
        for neuron_id, score in neurons.items():
            result.append((str(layer_name), int(neuron_id), float(score)))
    return result


def _encode_images(images: torch.Tensor) -> tuple[torch.Tensor, str]:
    """Store ordinary [0, 1] images compactly without changing their values."""
    images = images.detach().cpu()
    if images.numel() and torch.isfinite(images).all():
        minimum = float(images.min())
        maximum = float(images.max())
        if minimum >= 0.0 and maximum <= 1.0:
            return (images.mul(255).round().to(torch.uint8), "uint8_0_255")
    return images.to(torch.float16), "float16_model_input"


def _decode_images(images: torch.Tensor, encoding: str) -> torch.Tensor:
    if encoding == "uint8_0_255":
        return images.float().div(255)
    if encoding == "float16_model_input":
        return images.float()
    raise ValueError(f"Unknown reference-image encoding: {encoding!r}")


def load_virtual_neuron_artifact(
    path: str | Path,
    *,
    decode_images: bool = True,
) -> dict[str, Any]:
    """Load a PURE artifact, optionally decoding images to float BCHW."""
    artifact = torch.load(Path(path), map_location="cpu", weights_only=False)
    if decode_images and artifact.get("reference_images") is not None:
        artifact["reference_images"] = _decode_images(
            artifact["reference_images"], artifact["image_encoding"]
        )
    return artifact


def virtual_neuron_images(
    artifact: Mapping[str, Any],
    virtual_neuron_id: int,
) -> torch.Tensor:
    """Return the BCHW samples assigned to one virtual neuron.

    ``load_virtual_neuron_artifact(..., decode_images=True)`` should be used
    before this helper. The returned tensor can be converted to PIL images and
    passed to the existing DINOv2 preprocessor.
    """
    images = artifact.get("reference_images")
    if images is None:
        raise ValueError(
            "This artifact contains only dataset indices; rerun PURE with "
            "store_images=True or reload the samples from the dataset."
        )
    try:
        positions = artifact["virtual_neurons"][int(virtual_neuron_id)]["positions"]
    except KeyError as error:
        available = sorted(artifact.get("virtual_neurons", {}))
        raise KeyError(
            f"Unknown virtual neuron {virtual_neuron_id}; available IDs: {available}."
        ) from error
    return images[positions]


class CachedCRPPURE:
    """Create PURE virtual neurons from a FeatureVisualization CRP cache.

    Parameters
    ----------
    feature_visualization:
        The already configured CRP FeatureVisualization object. Its dataset,
        attribution object, layer map, preprocessing function, and final
        maximization paths are reused.
    output_path:
        Root for resumable ``.pt`` artifacts, one per source neuron.
    inspection_layers:
        Optional target-layer -> earlier-layer mapping. If absent, the previous
        entry in ``feature_visualization.layer_map`` is used. An explicit map is
        recommended for branched architectures such as ResNet.
    reference_mode:
        ``"activation"`` reproduces original PURE (ActMax references).
        ``"relevance"`` clusters the RelMax references from the CRP experiment.
    n_clusters:
        A fixed number of virtual neurons, or ``"auto"`` to select the number
        with a silhouette-score search. Automatic mode may return one virtual
        neuron when the references do not support a reliable split.
    """

    def __init__(
        self,
        feature_visualization,
        output_path: str | Path,
        *,
        inspection_layers: Mapping[str, str] | None = None,
        reference_mode: str = "activation",
        n_clusters: ClusterCount = 2,
        n_references: int | None = None,
        batch_size: int = 8,
        random_state: int = 123,
        store_images: bool = True,
        composite_factory: Callable[[str], Composite] | None = None,
        max_auto_clusters: int = 6,
        min_cluster_size: int = 3,
        min_auto_silhouette: float = 0.1,
    ):
        if reference_mode not in {"activation", "relevance"}:
            raise ValueError("reference_mode must be 'activation' or 'relevance'.")
        if n_clusters != "auto" and (
            not isinstance(n_clusters, int)
            or isinstance(n_clusters, bool)
            or n_clusters < 2
        ):
            raise ValueError("n_clusters must be an integer >= 2 or 'auto'.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if max_auto_clusters < 2:
            raise ValueError("max_auto_clusters must be at least 2.")
        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2.")
        if not -1.0 <= min_auto_silhouette <= 1.0:
            raise ValueError("min_auto_silhouette must be between -1 and 1.")
        if n_references is not None:
            if n_references < 1:
                raise ValueError("n_references must be positive.")
            if n_clusters != "auto" and n_references < n_clusters:
                raise ValueError("n_references cannot be smaller than n_clusters.")

        self.fv = feature_visualization
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.inspection_layers = dict(inspection_layers or {})
        self.reference_mode = reference_mode
        self.n_clusters = n_clusters
        self.n_references = n_references
        self.batch_size = batch_size
        self.random_state = random_state
        self.store_images = store_images
        self.composite_factory = composite_factory or (lambda _layer: Composite())
        self.max_auto_clusters = int(max_auto_clusters)
        self.min_cluster_size = int(min_cluster_size)
        self.min_auto_silhouette = float(min_auto_silhouette)

    @property
    def maximization_path(self) -> Path:
        maximizer = self.fv.ActMax if self.reference_mode == "activation" else self.fv.RelMax
        return Path(maximizer.PATH)

    def inspection_layer_for(self, layer_name: str) -> str:
        if layer_name in self.inspection_layers:
            inspection_layer = self.inspection_layers[layer_name]
        else:
            ordered_layers = list(self.fv.layer_map)
            if layer_name not in ordered_layers:
                raise KeyError(f"Layer {layer_name!r} is absent from the CRP layer map.")
            position = ordered_layers.index(layer_name)
            if position == 0:
                raise ValueError(
                    f"PURE needs an earlier inspection layer for {layer_name!r}; "
                    "provide it through inspection_layers."
                )
            inspection_layer = ordered_layers[position - 1]

        if inspection_layer != INPUT_LAYER and inspection_layer not in self.fv.layer_map:
            raise KeyError(
                f"Inspection layer {inspection_layer!r} is absent from the CRP layer map."
            )
        return inspection_layer

    def cached_reference_indices(self, layer_name: str, neuron_id: int) -> np.ndarray:
        indices, _, _ = load_maximization(self.maximization_path, layer_name)
        if indices.ndim != 2:
            raise ValueError(
                f"Expected a [references, channels] cache for {layer_name!r}, "
                f"received {indices.shape}."
            )
        if neuron_id < 0 or neuron_id >= indices.shape[1]:
            raise IndexError(
                f"Neuron {neuron_id} is outside [0, {indices.shape[1] - 1}] "
                f"for layer {layer_name!r}."
            )

        result = np.asarray(indices[:, neuron_id], dtype=np.int64)
        result = result[result >= 0]
        if self.n_references is not None:
            result = result[: self.n_references]
        if len(result) == 0:
            raise ValueError(
                f"{layer_name}[{neuron_id}] has no valid cached references."
            )
        if self.n_clusters != "auto" and len(result) < self.n_clusters:
            raise ValueError(
                f"{layer_name}[{neuron_id}] has {len(result)} valid cached "
                f"references, fewer than n_clusters={self.n_clusters}."
            )
        return result

    def artifact_path(self, layer_name: str, neuron_id: int) -> Path:
        return self.output_path / layer_name / f"neuron_{neuron_id}.pt"

    @property
    def clustering_configuration(self) -> dict[str, Any]:
        """Return the settings that determine the virtual-neuron partition."""
        return {
            "n_clusters": self.n_clusters,
            "max_auto_clusters": self.max_auto_clusters,
            "min_cluster_size": self.min_cluster_size,
            "min_auto_silhouette": self.min_auto_silhouette,
            "random_state": self.random_state,
        }

    def _existing_artifact_is_compatible(self, output_file: Path) -> bool:
        """Prevent a different clustering mode from silently reusing a cache."""
        artifact = torch.load(output_file, map_location="cpu", weights_only=False)
        saved_configuration = artifact.get("clustering", {}).get("configuration")
        if saved_configuration is not None:
            return saved_configuration == self.clustering_configuration

        # Version-1 artifacts predate automatic detection. They can only be
        # reused for a fixed cluster count matching their stored centers.
        centers = artifact.get("cluster_centers")
        return (
            self.n_clusters != "auto"
            and torch.is_tensor(centers)
            and centers.ndim >= 1
            and centers.shape[0] == self.n_clusters
        )

    @staticmethod
    def _single_cluster(
        features: torch.Tensor,
        *,
        reason: str,
        mode: str,
        candidate_scores: Mapping[int, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        labels = torch.zeros(len(features), dtype=torch.long)
        centers = features.mean(dim=0, keepdim=True)
        metadata = {
            "mode": mode,
            "effective_n_clusters": 1,
            "silhouette_score": None,
            "cluster_sizes": [len(features)],
            "candidate_scores": dict(candidate_scores or {}),
            "reason": reason,
        }
        return labels, centers, metadata

    def _cluster_features(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Cluster PURE features using either a fixed or detected count."""
        features = features.detach().cpu().float()
        if features.ndim != 2:
            raise ValueError(
                "PURE clustering expects [references, features], received "
                f"{tuple(features.shape)}."
            )
        if len(features) == 0:
            raise ValueError("Cannot cluster an empty PURE feature tensor.")
        if not torch.isfinite(features).all():
            raise FloatingPointError("PURE features contain non-finite values.")

        feature_array = features.numpy()
        n_samples = len(feature_array)
        n_distinct = len(np.unique(feature_array, axis=0))
        mode = "auto" if self.n_clusters == "auto" else "fixed"

        if n_samples < 2:
            labels, centers, metadata = self._single_cluster(
                features,
                reason="Only one reference is available.",
                mode=mode,
            )
        elif n_distinct < 2:
            labels, centers, metadata = self._single_cluster(
                features,
                reason="All PURE feature vectors are identical.",
                mode=mode,
            )
        elif self.n_clusters != "auto":
            effective_count = min(self.n_clusters, n_samples, n_distinct)
            if effective_count < 2:
                labels, centers, metadata = self._single_cluster(
                    features,
                    reason="The fixed clustering can form only one cluster.",
                    mode=mode,
                )
            else:
                clusterer = KMeans(
                    n_clusters=effective_count,
                    n_init=20,
                    random_state=self.random_state,
                )
                labels_array = clusterer.fit_predict(feature_array)
                unique_labels, counts = np.unique(labels_array, return_counts=True)
                if len(unique_labels) < 2:
                    labels, centers, metadata = self._single_cluster(
                        features,
                        reason="KMeans collapsed to one distinct cluster.",
                        mode=mode,
                    )
                else:
                    labels = torch.from_numpy(labels_array).long()
                    centers = torch.from_numpy(clusterer.cluster_centers_).float()
                    score = (
                        float(silhouette_score(feature_array, labels_array))
                        if len(unique_labels) < n_samples
                        else None
                    )
                    metadata = {
                        "mode": mode,
                        "effective_n_clusters": len(unique_labels),
                        "silhouette_score": score,
                        "cluster_sizes": counts.tolist(),
                        "candidate_scores": {},
                        "reason": None,
                    }
        else:
            maximum_count = min(
                self.max_auto_clusters,
                n_distinct,
                n_samples - 1,
                n_samples // self.min_cluster_size,
            )
            candidate_scores: dict[int, dict[str, Any]] = {}
            best: dict[str, Any] | None = None

            for candidate_count in range(2, maximum_count + 1):
                clusterer = KMeans(
                    n_clusters=candidate_count,
                    n_init=20,
                    random_state=self.random_state,
                )
                labels_array = clusterer.fit_predict(feature_array)
                unique_labels, counts = np.unique(labels_array, return_counts=True)

                if len(unique_labels) != candidate_count:
                    candidate_scores[candidate_count] = {
                        "valid": False,
                        "reason": "KMeans collapsed clusters.",
                        "cluster_sizes": counts.tolist(),
                    }
                    continue
                if int(counts.min()) < self.min_cluster_size:
                    candidate_scores[candidate_count] = {
                        "valid": False,
                        "reason": "A cluster is smaller than min_cluster_size.",
                        "cluster_sizes": counts.tolist(),
                    }
                    continue

                score = float(silhouette_score(feature_array, labels_array))
                candidate_scores[candidate_count] = {
                    "valid": True,
                    "silhouette_score": score,
                    "cluster_sizes": counts.tolist(),
                }
                if best is None or score > best["score"]:
                    best = {
                        "score": score,
                        "labels": labels_array.copy(),
                        "centers": clusterer.cluster_centers_.copy(),
                        "cluster_sizes": counts.tolist(),
                        "n_clusters": candidate_count,
                    }

            if best is None:
                labels, centers, metadata = self._single_cluster(
                    features,
                    reason=(
                        "No candidate split satisfied the sample and minimum-"
                        "cluster-size constraints."
                    ),
                    mode=mode,
                    candidate_scores=candidate_scores,
                )
            elif best["score"] < self.min_auto_silhouette:
                labels, centers, metadata = self._single_cluster(
                    features,
                    reason=(
                        f"Best silhouette {best['score']:.4f} is below "
                        f"min_auto_silhouette={self.min_auto_silhouette:.4f}."
                    ),
                    mode=mode,
                    candidate_scores=candidate_scores,
                )
                metadata["best_rejected_silhouette"] = best["score"]
            else:
                labels = torch.from_numpy(best["labels"]).long()
                centers = torch.from_numpy(best["centers"]).float()
                metadata = {
                    "mode": mode,
                    "effective_n_clusters": best["n_clusters"],
                    "silhouette_score": best["score"],
                    "cluster_sizes": best["cluster_sizes"],
                    "candidate_scores": candidate_scores,
                    "reason": None,
                }

        metadata.update(
            {
                "configuration": self.clustering_configuration,
                "n_samples": n_samples,
                "n_distinct_points": n_distinct,
            }
        )
        return labels, centers, metadata

    def _load_reference_batch(self, indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        raw_images, _ = self.fv.get_data_concurrently(indices, preprocessing=False)
        if not torch.is_tensor(raw_images):
            raise TypeError(
                "CachedCRPPURE currently expects the CNN/ViT visualizer to return "
                f"a BCHW tensor, received {type(raw_images).__name__}."
            )
        model_input = self.fv.preprocess_data(raw_images).detach().requires_grad_(True)
        return raw_images.detach().cpu(), model_input

    def _conditional_features(
        self,
        layer_name: str,
        neuron_id: int,
        inspection_layer: str,
        reference_indices: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        feature_chunks = []
        image_chunks = []
        composite = self.composite_factory(layer_name)
        concept = (
            None
            if inspection_layer == INPUT_LAYER
            else self.fv.layer_map[inspection_layer]
        )

        for start in range(0, len(reference_indices), self.batch_size):
            batch_indices = reference_indices[start : start + self.batch_size].tolist()
            raw_images, model_input = self._load_reference_batch(batch_indices)
            record_layer = (
                [layer_name]
                if inspection_layer == INPUT_LAYER
                else [inspection_layer, layer_name]
            )
            result = self.fv.attribution(
                data=model_input,
                conditions=[{layer_name: [neuron_id]}],
                composite=composite,
                record_layer=record_layer,
                start_layer=layer_name,
                init_rel=lambda activation: activation.clamp(min=0),
                on_device="cpu",
                exclude_parallel=False,
            )

            if inspection_layer == INPUT_LAYER:
                if model_input.grad is None:
                    raise RuntimeError("Attribution produced no input gradient.")
                contribution = model_input.grad * model_input
                features = contribution.flatten(start_dim=1)
                features = features / (
                    features.abs().sum(dim=1, keepdim=True) + 1e-10
                )
            else:
                activation = result.activations[inspection_layer]
                relevance = result.relevances[inspection_layer]
                if activation.shape != relevance.shape:
                    raise RuntimeError(
                        f"Activation/relevance mismatch at {inspection_layer!r}: "
                        f"{tuple(activation.shape)} versus {tuple(relevance.shape)}."
                    )

                # With an empty Composite, ``relevance`` is the conditional
                # gradient. Gradient * activation is PURE's lower-layer
                # contribution.
                contribution = relevance * activation
                features = concept.attribute(
                    contribution,
                    layer_name=inspection_layer,
                    abs_norm=True,
                )
            feature_chunks.append(features.detach().cpu().float())
            if self.store_images:
                image_chunks.append(raw_images)

        return (
            torch.cat(feature_chunks, dim=0),
            torch.cat(image_chunks, dim=0) if image_chunks else None,
        )

    def decompose_neuron(
        self,
        layer_name: str,
        neuron_id: int,
        activation_score: float | None = None,
        *,
        overwrite: bool = False,
    ) -> Path:
        output_file = self.artifact_path(layer_name, neuron_id)
        if output_file.exists() and not overwrite:
            if self._existing_artifact_is_compatible(output_file):
                return output_file
            raise ValueError(
                f"Existing PURE artifact {output_file} was produced with a "
                "different clustering configuration. Rerun with overwrite=True "
                "or choose a different output_path."
            )

        reference_indices = self.cached_reference_indices(layer_name, neuron_id)
        inspection_layer = self.inspection_layer_for(layer_name)
        features, images = self._conditional_features(
            layer_name, neuron_id, inspection_layer, reference_indices
        )
        if not torch.isfinite(features).all():
            raise FloatingPointError(
                f"PURE features for {layer_name}[{neuron_id}] contain non-finite values."
            )

        labels, cluster_centers, clustering = self._cluster_features(features)
        effective_n_clusters = clustering["effective_n_clusters"]
        print(
            f"    detected {effective_n_clusters} virtual neuron(s)"
            f"; silhouette={clustering['silhouette_score']}",
            flush=True,
        )

        stored_images = None
        image_encoding = None
        if images is not None:
            stored_images, image_encoding = _encode_images(images)

        reference_indices_tensor = torch.as_tensor(
            reference_indices,
            dtype=torch.long,
        )

        virtual_neurons = {}

        for cluster_id in sorted(int(value) for value in torch.unique(labels)):
            cluster_mask = labels.eq(cluster_id)

            cluster_positions = torch.where(
                cluster_mask
            )[0]

            virtual_neurons[int(cluster_id)] = {
                "positions": cluster_positions,
                "reference_indices": (
                    reference_indices_tensor[
                        cluster_mask
                    ]
                ),
            }
        artifact = {
            "format_version": 2,
            "layer": layer_name,
            "neuron_id": int(neuron_id),
            "activation_score": activation_score,
            "inspection_layer": inspection_layer,
            "reference_mode": self.reference_mode,
            "reference_indices": torch.from_numpy(reference_indices.copy()),
            "pure_features": features,
            "cluster_labels": labels,
            "cluster_centers": cluster_centers,
            "clustering": clustering,
            "requested_n_clusters": self.n_clusters,
            "effective_n_clusters": effective_n_clusters,
            "virtual_neurons": virtual_neurons,
            "reference_images": stored_images,
            "image_encoding": image_encoding,
        }
        output_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_file = output_file.with_suffix(".tmp")
        torch.save(artifact, temporary_file)
        temporary_file.replace(output_file)
        return output_file

    def run(
        self,
        top_neurons: Mapping[str, Mapping[int, float]],
        *,
        overwrite: bool = False,
    ) -> dict[str, dict[int, str]]:
        """Decompose selected neurons and checkpoint after every neuron."""
        neurons = _normalise_top_neurons(top_neurons)
        manifest: dict[str, dict[int, str]] = {}
        for index, (layer_name, neuron_id, score) in enumerate(neurons, start=1):
            print(
                f"[{index}/{len(neurons)}] PURE {layer_name}[{neuron_id}]",
                flush=True,
            )
            output_file = self.decompose_neuron(
                layer_name,
                neuron_id,
                activation_score=score,
                overwrite=overwrite,
            )
            manifest.setdefault(layer_name, {})[neuron_id] = str(output_file)
            torch.save(manifest, self.output_path / "manifest.pt")
        return manifest
