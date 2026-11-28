import numpy as np
import torch
from transformers import AutoImageProcessor

from interpretability.adapters.semanticlens.base import (
    PreparedBatch,
    SemanticLensAdapter
)


class VGG16Adapter(SemanticLensAdapter):
    def __init__(
        self,
        processor=None,
        model_name="timm/vgg16.tv_in1k",
    ):
        # Explicitly retain the checkpoint's saved slow processor. This avoids
        # a version-dependent switch to the fast implementation and keeps
        # preprocessing reproducible across Transformers releases.
        self.processor = (
            processor
            if processor is not None
            else AutoImageProcessor.from_pretrained(
                model_name,
                use_fast=False,
            )
        )

    def prepare_batch(
        self,
        images,
        device,
    ) -> PreparedBatch:
        if isinstance(images, torch.Tensor):
            pixel_values = images.to(device)
        else:
            # The shared collator intentionally preserves PIL images as a
            # list. Let the model's own processor resize and normalize them.
            inputs = self.processor(
                images=list(images),
                return_tensors="pt",
            )
            pixel_values = inputs["pixel_values"].to(device)

        return PreparedBatch(
            kwargs={"pixel_values": pixel_values},
        )

    def canonicalize_activations(
        self,
        activations: torch.Tensor,
        prepared_batch: PreparedBatch,
    ) -> torch.Tensor:
        """
        VGG16 convolution output already has the canonical shape:

            [batch, channels, height, width]
        """

        if activations.ndim != 4:
            raise ValueError(
                "Expected VGG16 activations with shape "
                f"[B, C, H, W], got {tuple(activations.shape)}"
            )

        return activations

    def create_heatmap(
            self,
            neuron_activation,
    ):
        if neuron_activation.ndim != 2:
            raise ValueError(
                "Expected VGG16 activation [H, W], "
                f"got {tuple(neuron_activation.shape)}"
            )

        return (
            neuron_activation
            .detach()
            .cpu()
            .float()
            .numpy()
        )
