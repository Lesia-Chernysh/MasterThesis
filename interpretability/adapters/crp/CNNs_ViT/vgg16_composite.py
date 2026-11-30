"""Zennit composites for the timm VGG16 image classifier."""

from zennit.composites import EpsilonPlusFlat


class VGG16ReferenceEpsilonPlusFlat(EpsilonPlusFlat):
    """Do not attach a propagation hook to the attribution start layer."""

    def __init__(self, skip_layer: str, **kwargs):
        if not skip_layer:
            raise ValueError("A VGG16 reference composite requires skip_layer.")
        super().__init__(**kwargs)
        self.skip_layer = skip_layer

    def mapping(self, ctx, name, module):
        if name == self.skip_layer:
            return None
        return super().mapping(ctx, name, module)


def get_vgg16_composite():
    """Composite used while collecting VGG16 CRP maximizations."""
    return EpsilonPlusFlat(
        epsilon=1e-6,
        zero_params=["bias"],
    )


def get_vgg16_reference_composite(layer: str):
    """Layer-specific composite used to render cached VGG16 references."""
    return VGG16ReferenceEpsilonPlusFlat(
        skip_layer=layer,
        epsilon=1e-6,
        zero_params=["bias"],
    )
