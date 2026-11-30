# PURE with cached CRP references

`CachedCRPPURE` adapts PURE to the project's existing CRP objects and files.
It does not rerun CRP collection or statistics. For every selected source
neuron it:

1. reads its cached reference indices from `ActMax` or `RelMax`;
2. conditions attribution on the source neuron;
3. represents each reference by gradient-times-activation contributions at an
   earlier inspection layer;
4. clusters those representations into virtual neurons;
5. atomically saves one resumable artifact per source neuron.

Use `reference_mode="activation"` to reproduce the original PURE method. Use
`reference_mode="relevance"` only as a separate experimental variant based on
the CRP RelMax references.

```python
from configs.general_cofig import OUTPUTS
from interpretability.attribution_methods.pure import CachedCRPPURE

pure = CachedCRPPURE(
    feature_visualization=feature_visualization,
    output_path=OUTPUTS / "pure" / "resnet50",
    reference_mode="activation",
    n_clusters=2,
    n_references=40,
    batch_size=8,
    store_images=True,
)

# Same nested dictionary used by the activation and CRP experiments:
# {layer_name: {channel_id: activation_score}}
manifest = pure.run(top_neurons)
```

Artifacts are written to
`<output_path>/<layer>/neuron_<channel>.pt`. Each contains aligned reference
indices, conditional PURE features, cluster labels, cluster centers, and the
reference images. A virtual-neuron identity is therefore the triple
`(layer, source_neuron_id, cluster_id)`.

The default inspection layer is the preceding entry in the CRP `layer_map`.
For residual or otherwise branched models, pass an explicit mapping when the
default is not the lower layer whose circuit should be studied:

```python
pure = CachedCRPPURE(
    feature_visualization,
    OUTPUTS / "pure" / "resnet50",
    inspection_layers={
        "layer4.2.conv2": "layer4.2.conv1",
        "layer4.2.conv3": "layer4.2.conv2",
    },
)
```

For a first recorded layer, the model input can be used as the lower circuit:

```python
inspection_layers={"conv1": "__input__"}
```

This clusters normalized input `gradient * activation` maps and can be more
memory-intensive than using a lower hidden layer.

To retrieve the samples for DINOv2:

```python
from torchvision.transforms.functional import to_pil_image
from interpretability.attribution_methods.pure import (
    load_virtual_neuron_artifact,
    virtual_neuron_images,
)

artifact = load_virtual_neuron_artifact(
    OUTPUTS / "pure" / "resnet50" / "layer4.2.conv3" / "neuron_17.pt"
)

for virtual_id in artifact["virtual_neurons"]:
    tensors = virtual_neuron_images(artifact, virtual_id)
    images = [to_pil_image(image.clamp(0, 1)) for image in tensors]
    # embeddings = embed_reference_images(images)
```
