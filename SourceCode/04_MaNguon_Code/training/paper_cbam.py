"""Paper CBAM, registered locally without changing the installed Ultralytics package."""

from copy import deepcopy

import torch
from torch import nn


class PaperCBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel=7):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(),
                                 nn.Conv2d(hidden, channels, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x):
        channel = self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True))
        x = x * channel.sigmoid()
        spatial = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)
        return x * self.spatial(spatial).sigmoid()


def register():
    import ultralytics.nn.tasks as tasks
    tasks.PaperCBAM = PaperCBAM


def architecture(base):
    register()
    config = deepcopy(base.model.yaml)
    config['nc'] = 1
    original_head = len(config['backbone']) + len(config['head']) - 1
    sources, repeats, name, arguments = config['head'].pop()
    if name != 'Detect' or len(sources) != 3:
        raise ValueError('Expected the approved YOLOv8 three-scale Detect head')
    channels = [branch[0].conv.in_channels for branch in base.model.model[-1].cv2]
    config['head'].extend([[source, 1, 'PaperCBAM', [channel]] for source, channel in zip(sources, channels)])
    config['head'].append([[original_head + i for i in range(3)], repeats, name, arguments])
    return config, original_head


def transfer(base, target, old_head, new_head):
    """Move head keys as well as the backbone; added attention remains newly initialized."""
    destination = target.model.state_dict()
    compatible = {}
    for key, value in base.model.float().state_dict().items():
        parts = key.split('.')
        if parts[0] == 'model' and parts[1] == str(old_head):
            parts[1] = str(new_head)
        mapped = '.'.join(parts)
        if mapped in destination and destination[mapped].shape == value.shape:
            compatible[mapped] = value
        elif (mapped in destination and f'model.{new_head}.cv3.' in mapped
              and destination[mapped].shape[0] == 1 and value.shape[0] == 80
              and destination[mapped].shape[1:] == value.shape[1:]):
            compatible[mapped] = value[:1].clone()  # COCO class 0 is person.
    target.model.load_state_dict(compatible, strict=False)
    return {'transferred_tensors': len(compatible), 'target_tensors': len(destination)}
