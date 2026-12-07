# Third-party notice: `DGCNN_SIEVE_INPUT` and `DCP_SIEVE` in this file are adapted from learning3d
# (https://github.com/vinits5/learning3d) and remain under learning3d's MIT License, reproduced
# below exactly as published by learning3d (including its copyright line; also in LICENSE_learning3d).
# The rest of this file is SolverX code under the repository's SolverX Non-Commercial Research License.
#
# The MIT License
#
# Copyright (c) 2010-2019 Google, Inc. http://angularjs.org
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""SIEVE + DCP: point cloud registration on ModelNet40.

Model: the DCP classes of learning3d (https://github.com/vinits5/learning3d, MIT).
`DGCNN_SIEVE_INPUT` and `DCP_SIEVE` below are adapted from learning3d's `DGCNN` and `DCP`.
The only change is that frozen SIEVE features are concatenated to xyz at the DGCNN input.
Training protocol: `main.py` of the original DCP code (https://github.com/WangYueFt/dcp), i.e.
its ModelNet40 loader, loss and metrics.

Setup: make `learning3d` importable (clone it and add the folder that contains the clone to
PYTHONPATH), then put this file, `downstream/sieve_features.py` and `pretrain/gatr/` next to DCP's
`main.py`. In `main.py`, build the model with

    sieve = load_sieve_encoder("pretrain_weights/pretrained_SIEVE_encoder_weight.pt", "cuda")
    net = DCP_SIEVE(DGCNN_SIEVE_INPUT(emb_dims=512), cycle=False).cuda()     # instead of DCP(args)

and, in `train_one_epoch` / `test_one_epoch`, replace `net(src, target)` (src, target: [B, 3, N]) with

    out = forward_with_sieve(net, sieve, template=target.transpose(2, 1), source=src.transpose(2, 1))
    rotation_ab_pred, translation_ab_pred = out["est_R"], out["est_t"]
    rotation_ba_pred, translation_ba_pred = out["est_R_"], out["est_t_"]

Hyperparameters are in config.yaml.
"""
import torch
import torch.nn.functional as F

from learning3d.ops import transform_functions as transform
from learning3d.utils import get_graph_feature, Transformer, SVDHead, Identity
from sieve_features import compute_sieve_features, load_sieve_encoder, SIEVE_DIM  # noqa: F401


class DGCNN_SIEVE_INPUT(torch.nn.Module):
	"""DGCNN whose input is xyz concatenated with SIEVE features: [B, 3 + sieve_dims, N]."""

	def __init__(self, emb_dims=512, sieve_dims=SIEVE_DIM):
		super().__init__()
		self.emb_dims = emb_dims
		self.sieve_dims = sieve_dims

		in_channels = (3 + sieve_dims) * 2  # get_graph_feature doubles the channels
		self.conv1 = torch.nn.Conv2d(in_channels, 64, kernel_size=1, bias=False)
		self.conv2 = torch.nn.Conv2d(64, 64, kernel_size=1, bias=False)
		self.conv3 = torch.nn.Conv2d(64, 128, kernel_size=1, bias=False)
		self.conv4 = torch.nn.Conv2d(128, 256, kernel_size=1, bias=False)
		self.conv5 = torch.nn.Conv2d(512, emb_dims, kernel_size=1, bias=False)
		self.bn1 = torch.nn.BatchNorm2d(64)
		self.bn2 = torch.nn.BatchNorm2d(64)
		self.bn3 = torch.nn.BatchNorm2d(128)
		self.bn4 = torch.nn.BatchNorm2d(256)
		self.bn5 = torch.nn.BatchNorm2d(emb_dims)

	def forward(self, points, sieve_features):
		"""
		Args:
			points:         [B, N, 3]
			sieve_features: [B, sieve_dims, N] frozen SIEVE features
		Returns:
			[B, emb_dims, N]
		"""
		x = torch.cat((points.permute(0, 2, 1), sieve_features), dim=1)  # [B, 3 + sieve_dims, N]
		batch_size, _, num_points = x.size()
		x = get_graph_feature(x)

		x = F.relu(self.bn1(self.conv1(x)))
		x1 = x.max(dim=-1, keepdim=True)[0]
		x = F.relu(self.bn2(self.conv2(x)))
		x2 = x.max(dim=-1, keepdim=True)[0]
		x = F.relu(self.bn3(self.conv3(x)))
		x3 = x.max(dim=-1, keepdim=True)[0]
		x = F.relu(self.bn4(self.conv4(x)))
		x4 = x.max(dim=-1, keepdim=True)[0]

		x = torch.cat((x1, x2, x3, x4), dim=1)
		return F.relu(self.bn5(self.conv5(x))).view(batch_size, -1, num_points)


class DCP_SIEVE(torch.nn.Module):
	"""learning3d's DCP with a SIEVE-aware feature model; transformer and SVD head unchanged."""

	def __init__(self, feature_model, cycle=False, pointer_='transformer', head='svd'):
		super().__init__()
		self.cycle = cycle
		self.emb_nn = feature_model
		emb_dims = self.emb_nn.emb_dims

		if pointer_ == 'identity':
			self.pointer = Identity()
		elif pointer_ == 'transformer':
			self.pointer = Transformer(emb_dims, n_blocks=1, dropout=0.0, ff_dims=1024, n_heads=4)
		else:
			raise ValueError(pointer_)

		if head == 'svd':
			self.head = SVDHead(emb_dims)
		else:
			raise ValueError(head)

	def forward(self, template, source, template_sieve, source_sieve):
		source_features = self.emb_nn(source, source_sieve)
		template_features = self.emb_nn(template, template_sieve)

		source_features_p, template_features_p = self.pointer(source_features, template_features)
		source_features = source_features + source_features_p
		template_features = template_features + template_features_p

		rotation_ab, translation_ab = self.head(source_features, template_features, source, template)
		if self.cycle:
			rotation_ba, translation_ba = self.head(template_features, source_features, template, source)
		else:
			rotation_ba = rotation_ab.transpose(2, 1).contiguous()
			translation_ba = -torch.matmul(rotation_ba, translation_ab.unsqueeze(2)).squeeze(2)

		return {'est_R': rotation_ab,
				'est_t': translation_ab,
				'est_R_': rotation_ba,
				'est_t_': translation_ba,
				'est_T': transform.convert2transformation(rotation_ab, translation_ab),
				'r': template_features - source_features,
				'transformed_source': transform.transform_point_cloud(source, rotation_ab, translation_ab)}


def forward_with_sieve(model, sieve_encoder, template, source):
	"""template, source: [B, N, 3]. Computes frozen SIEVE features for both clouds, then runs DCP_SIEVE."""
	template_sieve = compute_sieve_features(sieve_encoder, template).transpose(1, 2)  # [B, SIEVE_DIM, N]
	source_sieve = compute_sieve_features(sieve_encoder, source).transpose(1, 2)
	return model(template, source, template_sieve, source_sieve)
